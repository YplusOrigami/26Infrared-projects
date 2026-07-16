"""
Himawari-8/9 S3 access helpers.

Data source (public, anonymous):
  noaa-himawari8  -- 2015-07 to 2022-12-12
  noaa-himawari9  -- 2022-12-13 onwards

L1b full-disk path pattern:
  s3://<bucket>/AHI-L1b-FLDK/YYYY/MM/DD/HHMM/
  HS_H08_YYYYMMDD_HHMM_B13_FLDK_R20_S{kk}10.DAT.bz2   (kk = 01..10)

B13 (10.4 µm) native grid: 5500 × 5500 px at 2 km/px (geostationary projection).
"""

from __future__ import annotations

import logging
import tempfile
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

# Himawari-9 became operational on this date (UTC).
_H09_CUTOVER = datetime(2022, 12, 13, tzinfo=timezone.utc)

# B13 full-disk native shape after assembling all 10 segments.
NATIVE_HW = (5500, 5500)
N_SEGMENTS = 10


def _bucket_and_sat(dt: datetime) -> tuple[str, str]:
    """Return (bucket_name, satellite_code) for the given UTC datetime."""
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    if dt >= _H09_CUTOVER:
        return "noaa-himawari9", "H09"
    return "noaa-himawari8", "H08"


def snap_to_10min(dt: datetime) -> datetime:
    """Round dt DOWN to the nearest 10-minute boundary (Himawari cadence)."""
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    snapped_min = (dt.minute // 10) * 10
    return dt.replace(minute=snapped_min, second=0, microsecond=0)


def s3_segment_keys(dt: datetime, band: str = "B13") -> list[str]:
    """
    Return the 10 S3 keys (without s3:// prefix) for a full-disk B13 scan.

    Parameters
    ----------
    dt   : UTC datetime (will be snapped to nearest 10-min boundary)
    band : AHI band code, default 'B13'
    """
    dt = snap_to_10min(dt)
    bucket, sat = _bucket_and_sat(dt)
    prefix = (
        f"{bucket}/AHI-L1b-FLDK/"
        f"{dt.year:04d}/{dt.month:02d}/{dt.day:02d}/"
        f"{dt.hour:02d}{dt.minute:02d}/"
    )
    # Resolution is R20 for all IR bands (2 km)
    keys = [
        f"{prefix}HS_{sat}_{dt.year:04d}{dt.month:02d}{dt.day:02d}_"
        f"{dt.hour:02d}{dt.minute:02d}_{band}_FLDK_R20_S{k:02d}{N_SEGMENTS:02d}.DAT.bz2"
        for k in range(1, N_SEGMENTS + 1)
    ]
    return keys


def fetch_b13_fulldisc(
    dt: datetime,
    out_hw: tuple[int, int] = (1000, 1000),
    cache_dir: Path | None = None,
) -> np.ndarray | None:
    """
    Download B13 full-disk HSD data for the given UTC time, return float32 (H, W) in Kelvin.

    Steps:
      1. Compute the 10 S3 keys for the snapped timestamp.
      2. Download segments (uses cache_dir to avoid re-downloading).
      3. Load with satpy ahi_hsd reader, calibrate to brightness temperature.
      4. Convert to numpy, resize to out_hw via block-averaging.

    Returns None if any segment is missing on S3 or satpy fails.

    Parameters
    ----------
    dt       : UTC datetime (snapped internally to 10-min boundary)
    out_hw   : (height, width) of the output array, default (1000, 1000)
    cache_dir: local directory to cache downloaded .DAT.bz2 files
               (uses a temp dir if None — files deleted after this call)
    """
    try:
        import s3fs
        from satpy import Scene
    except ImportError as exc:
        raise ImportError(
            "satpy and s3fs are required for Himawari data. "
            "Install: pip install satpy s3fs"
        ) from exc

    dt = snap_to_10min(dt)
    keys = s3_segment_keys(dt)
    fs = s3fs.S3FileSystem(anon=True)

    # Check all segments exist before downloading
    missing = [k for k in keys if not fs.exists(k)]
    if missing:
        log.debug("Missing %d/%d segments for %s: %s",
                  len(missing), N_SEGMENTS, dt.isoformat(), missing[0])
        return None

    use_tmp = cache_dir is None
    tmp_ctx = tempfile.TemporaryDirectory() if use_tmp else None
    work_dir = Path(tmp_ctx.name if use_tmp else cache_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    try:
        local_files: list[str] = []
        for key in keys:
            fname = key.split("/")[-1]
            local_path = work_dir / fname
            if not local_path.exists():
                fs.get(key, str(local_path))
            local_files.append(str(local_path))

        scn = Scene(filenames=local_files, reader="ahi_hsd")
        scn.load(["B13"], calibration="brightness_temperature")
        da = scn["B13"]

        arr = np.array(da, dtype=np.float32)   # (5500, 5500)
        arr = _resize(arr, out_hw)
        return arr

    except Exception as exc:
        log.warning("satpy failed for %s: %s", dt.isoformat(), exc)
        return None
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def fetch_b13_multibands(
    dt: datetime,
    bands: list[str],
    out_hw: tuple[int, int] = (1000, 1000),
    cache_dir: Path | None = None,
) -> np.ndarray | None:
    """
    Download multiple AHI bands for the given UTC time.
    Returns float32 array (C, H, W) in Kelvin, or None if any band is missing.

    For IR bands (B07–B16) all are R20 (2 km). B01/B02/B04 are R10 (1 km) and
    B03 is R05 (0.5 km) — satpy reprojects them to a common grid automatically.
    """
    try:
        import s3fs
        from satpy import Scene
    except ImportError as exc:
        raise ImportError(
            "satpy and s3fs are required for Himawari data. "
            "Install: pip install satpy s3fs"
        ) from exc

    dt = snap_to_10min(dt)
    fs = s3fs.S3FileSystem(anon=True)

    use_tmp = cache_dir is None
    tmp_ctx = tempfile.TemporaryDirectory() if use_tmp else None
    work_dir = Path(tmp_ctx.name if use_tmp else cache_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    try:
        all_keys: list[str] = []
        for band in bands:
            all_keys.extend(s3_segment_keys(dt, band=band))

        missing = [k for k in all_keys if not fs.exists(k)]
        if missing:
            log.debug("Missing segments for %s: %s", dt.isoformat(), missing[:3])
            return None

        local_files: list[str] = []
        for key in all_keys:
            fname = key.split("/")[-1]
            local_path = work_dir / fname
            if not local_path.exists():
                fs.get(key, str(local_path))
            local_files.append(str(local_path))

        scn = Scene(filenames=local_files, reader="ahi_hsd")
        scn.load(bands, calibration="brightness_temperature")

        layers = []
        for band in bands:
            arr = np.array(scn[band], dtype=np.float32)
            arr = _resize(arr, out_hw)
            layers.append(arr)

        return np.stack(layers, axis=0)   # (C, H, W)

    except Exception as exc:
        log.warning("satpy failed for %s: %s", dt.isoformat(), exc)
        return None
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def _resize(arr: np.ndarray, out_hw: tuple[int, int]) -> np.ndarray:
    """
    Downsample (H, W) float32 array to out_hw by block-averaging.

    Uses integer block sizes; if the input doesn't divide evenly the
    remainder rows/cols are dropped (negligible at 5500 → 1000).
    NaN pixels (space/fill) are excluded from the mean.
    """
    src_h, src_w = arr.shape
    tgt_h, tgt_w = out_hw

    if (src_h, src_w) == (tgt_h, tgt_w):
        return arr

    bh = src_h // tgt_h   # block height (5 for 5500→1000)
    bw = src_w // tgt_w   # block width

    # Trim to exact multiple
    arr = arr[: tgt_h * bh, : tgt_w * bw]

    # Reshape to (tgt_h, bh, tgt_w, bw) then nanmean over block dims
    arr = arr.reshape(tgt_h, bh, tgt_w, bw)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        result = np.nanmean(arr, axis=(1, 3)).astype(np.float32)

    return result
