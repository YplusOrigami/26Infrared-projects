"""
fetch_satellite.py — 按需拉取 GOES / Himawari 卫星数据并存入 /data/raw/

用法示例:
    # 拉取 Himawari 数据
    python fetch_satellite.py --satellite himawari --demand /data/benchmark/typhoon_prediction/train.parquet

    # 拉取 GOES-16/18 数据
    python fetch_satellite.py --satellite goes16 --demand my_demand.parquet

    # 指定波段、分辨率和输出目录
    python fetch_satellite.py --satellite himawari --demand demand.parquet \\
        --bands B13 --out-hw 1000 1000 --output /data/raw/himawari \\
        --workers 4 --skip-existing

"需求"文件 (parquet) 必须包含 timestamp 列（ISO 字符串或 datetime64），
每行代表一个所需的时间步。重复时间戳自动去重。

输出格式:
    <output_dir>/<YYYY>/<MMDD>/<HHMM>_<band>.npy   — float32 numpy 数组
    <output_dir>/manifest.parquet                   — 所有已下载帧的记录
"""

from __future__ import annotations

import argparse
import logging
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# GOES helpers
# ---------------------------------------------------------------------------

# GOES 数据存放在 NOAA 公开 S3 存储桶中
_GOES_BUCKETS = {
    "goes16": "noaa-goes16",
    "goes18": "noaa-goes18",
    "goes17": "noaa-goes17",
}

# ABI L1b 全圆盘 (Full Disk) 产品
_GOES_PRODUCT = "ABI-L1b-RadF"

# 默认使用 C13（10.3 µm，近似 Himawari B13 的清洁窗口通道）
_GOES_DEFAULT_BAND = "C13"

# 原始像素分辨率（全圆盘 2 km 通道）
_GOES_NATIVE_HW = (5424, 5424)  # C13 native


def _goes_snap_10min(dt: datetime) -> datetime:
    """将时间对齐到最近 10 分钟边界（向下取整）。"""
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    snapped = dt.replace(minute=(dt.minute // 10) * 10, second=0, microsecond=0)
    return snapped


def _goes_s3_prefix(dt: datetime, satellite: str, band: str) -> str:
    """
    返回 GOES ABI-L1b-RadF 某通道在某小时内的 S3 前缀。

    路径结构:
      s3://<bucket>/ABI-L1b-RadF/<year>/<doy>/<hour>/
      OR_ABI-L1b-RadF-M6C13_G16_s<start>_e<end>_c<create>.nc
    """
    bucket = _GOES_BUCKETS[satellite]
    doy = dt.timetuple().tm_yday
    prefix = (
        f"{bucket}/{_GOES_PRODUCT}/{dt.year:04d}/{doy:03d}/{dt.hour:02d}/"
    )
    return prefix


def fetch_goes_band(
    dt: datetime,
    satellite: str,
    band: str = _GOES_DEFAULT_BAND,
    out_hw: tuple[int, int] = (1000, 1000),
    cache_dir: Path | None = None,
) -> np.ndarray | None:
    """
    下载 GOES ABI L1b 全圆盘辐射率文件，返回亮温 float32 (H, W)（开尔文）。

    Parameters
    ----------
    dt        : UTC 时间（内部对齐到 10 分钟边界）
    satellite : 'goes16' | 'goes17' | 'goes18'
    band      : ABI 通道代码，如 'C13'，默认 'C13'（10.3 µm 清洁窗口）
    out_hw    : 输出 (H, W)，默认 (1000, 1000)
    cache_dir : 本地缓存目录；None 时使用临时目录（调用后删除）

    Returns None if data not found or processing failed.
    """
    try:
        import s3fs
    except ImportError as exc:
        raise ImportError("s3fs is required. Install: pip install s3fs") from exc

    dt = _goes_snap_10min(dt)
    fs = s3fs.S3FileSystem(anon=True)

    prefix = _goes_s3_prefix(dt, satellite, band)
    band_num = band.lstrip("C")

    # 列出该小时下所有 netCDF 文件，找最接近目标分钟的那个
    try:
        all_files = fs.ls(prefix)
    except FileNotFoundError:
        log.debug("GOES prefix not found: %s", prefix)
        return None

    # 文件名示例: OR_ABI-L1b-RadF-M6C13_G16_s20231234500000_...nc
    target_minute = dt.minute
    candidates = [f for f in all_files if f"C{band_num:>02s}" in f.split("/")[-1]]
    if not candidates:
        log.debug("No GOES %s files for %s at prefix %s", band, dt.isoformat(), prefix)
        return None

    def _parse_start_minute(path: str) -> int:
        """从文件名中提取起始分钟。"""
        fname = path.split("/")[-1]
        # _s<YYYYDOYHHMMSSf>_
        try:
            s_idx = fname.index("_s") + 2
            # YYYYDDDHHMMSSf → position 7,8 are HH, 9,10 are MM
            mm = int(fname[s_idx + 9 : s_idx + 11])
            return mm
        except (ValueError, IndexError):
            return -1

    best = min(candidates, key=lambda p: abs(_parse_start_minute(p) - target_minute))

    import tempfile

    use_tmp = cache_dir is None
    tmp_ctx = tempfile.TemporaryDirectory() if use_tmp else None
    work_dir = Path(tmp_ctx.name if use_tmp else cache_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    try:
        fname = best.split("/")[-1]
        local_path = work_dir / fname
        if not local_path.exists():
            log.debug("Downloading %s", best)
            fs.get(best, str(local_path))

        arr = _load_goes_nc(local_path, out_hw)
        return arr

    except Exception as exc:
        log.warning("Failed to process GOES file %s: %s", best, exc)
        return None
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def _load_goes_nc(nc_path: Path, out_hw: tuple[int, int]) -> np.ndarray:
    """
    从 GOES ABI L1b netCDF 文件读取辐射率并转换为亮温。

    使用 Planck 逆函数: T = fk2 / (log(fk1 / (rad + 1e-10)) - 1) / bc2 (simplified)
    GOES ABI 文件自带校正系数 (planck_fk1, planck_fk2, planck_bc1, planck_bc2)。
    """
    try:
        import netCDF4 as nc  # type: ignore
    except ImportError:
        # fallback: use xarray/h5py
        return _load_goes_nc_xarray(nc_path, out_hw)

    with nc.Dataset(str(nc_path)) as ds:
        rad = ds["Rad"][:].astype(np.float32)  # (H, W) radiance
        fk1 = float(ds["planck_fk1"][:])
        fk2 = float(ds["planck_fk2"][:])
        bc1 = float(ds["planck_bc1"][:])
        bc2 = float(ds["planck_bc2"][:])

    # Planck function inversion → brightness temperature
    bt = (fk2 / (np.log(fk1 / (rad + 1e-10) + 1.0)) - bc1) / bc2
    bt = bt.astype(np.float32)
    # Fill/space pixels (rad near 0 or very negative BT) → NaN
    bt[bt < 100.0] = np.nan

    return _resize(bt, out_hw)


def _load_goes_nc_xarray(nc_path: Path, out_hw: tuple[int, int]) -> np.ndarray:
    """fallback: xarray 读取 GOES netCDF。"""
    try:
        import xarray as xr
    except ImportError as exc:
        raise ImportError(
            "netCDF4 or xarray is required for GOES data. "
            "Install: pip install netCDF4  (or xarray)"
        ) from exc

    ds = xr.open_dataset(str(nc_path))
    rad = ds["Rad"].values.astype(np.float32)
    fk1 = float(ds["planck_fk1"].values)
    fk2 = float(ds["planck_fk2"].values)
    bc1 = float(ds["planck_bc1"].values)
    bc2 = float(ds["planck_bc2"].values)
    ds.close()

    bt = (fk2 / (np.log(fk1 / (rad + 1e-10) + 1.0)) - bc1) / bc2
    bt = bt.astype(np.float32)
    bt[bt < 100.0] = np.nan
    return _resize(bt, out_hw)


# ---------------------------------------------------------------------------
# Himawari helpers (thin wrapper around existing himawari_s3.py)
# ---------------------------------------------------------------------------


def fetch_himawari_band(
    dt: datetime,
    band: str = "B13",
    out_hw: tuple[int, int] = (1000, 1000),
    cache_dir: Path | None = None,
) -> np.ndarray | None:
    """
    下载 Himawari-8/9 AHI 全圆盘数据，返回亮温 float32 (H, W)（开尔文）。

    代理到项目已有的 himawari_s3.fetch_b13_fulldisc 或 fetch_b13_multibands。
    """
    from preprocess.himawari_s3 import fetch_b13_fulldisc, fetch_b13_multibands

    if band == "B13":
        return fetch_b13_fulldisc(dt, out_hw=out_hw, cache_dir=cache_dir)
    else:
        result = fetch_b13_multibands(dt, bands=[band], out_hw=out_hw, cache_dir=cache_dir)
        return result[0] if result is not None else None


# ---------------------------------------------------------------------------
# 共用 resize（从 himawari_s3 复制，避免循环导入时的依赖问题）
# ---------------------------------------------------------------------------


def _resize(arr: np.ndarray, out_hw: tuple[int, int]) -> np.ndarray:
    """block-average 下采样 float32 (H, W) 到 out_hw。"""
    import warnings

    src_h, src_w = arr.shape[-2], arr.shape[-1]
    tgt_h, tgt_w = out_hw
    if (src_h, src_w) == (tgt_h, tgt_w):
        return arr
    bh, bw = src_h // tgt_h, src_w // tgt_w
    arr = arr[..., : tgt_h * bh, : tgt_w * bw]
    arr = arr.reshape(tgt_h, bh, tgt_w, bw)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(arr, axis=(1, 3)).astype(np.float32)


# ---------------------------------------------------------------------------
# 核心调度：解析需求文件 → 并发拉取 → 保存
# ---------------------------------------------------------------------------


def _parse_timestamps(demand_path: Path) -> list[datetime]:
    """从 parquet 文件读取 timestamp 列，去重后返回 UTC datetime 列表。"""
    df = pd.read_parquet(demand_path, columns=["timestamp"])
    ts = pd.to_datetime(df["timestamp"], utc=True).drop_duplicates().sort_values()
    return [t.to_pydatetime() for t in ts]


def _out_path(base: Path, dt: datetime, band: str) -> Path:
    """生成输出文件路径: <base>/<YYYY>/<MMDD>/<HHMM>_<band>.npy"""
    return (
        base
        / f"{dt.year:04d}"
        / f"{dt.month:02d}{dt.day:02d}"
        / f"{dt.hour:02d}{dt.minute:02d}_{band}.npy"
    )


def _fetch_one(
    dt: datetime,
    satellite: str,
    band: str,
    out_hw: tuple[int, int],
    base_out: Path,
    cache_dir: Path | None,
    skip_existing: bool,
) -> dict:
    """拉取单个时间步，返回结果记录字典（供 manifest 使用）。"""
    out_file = _out_path(base_out, dt, band)

    if skip_existing and out_file.exists():
        log.debug("skip existing %s", out_file)
        return {"timestamp": dt.isoformat(), "band": band, "path": str(out_file), "status": "cached"}

    if satellite == "himawari":
        arr = fetch_himawari_band(dt, band=band, out_hw=out_hw, cache_dir=cache_dir)
    else:
        arr = fetch_goes_band(dt, satellite=satellite, band=band, out_hw=out_hw, cache_dir=cache_dir)

    if arr is None:
        log.warning("No data for %s %s %s", satellite, band, dt.isoformat())
        return {"timestamp": dt.isoformat(), "band": band, "path": "", "status": "missing"}

    out_file.parent.mkdir(parents=True, exist_ok=True)
    np.save(str(out_file), arr)
    log.info("saved %s", out_file)
    return {"timestamp": dt.isoformat(), "band": band, "path": str(out_file), "status": "ok"}


def run(
    demand_path: Path,
    satellite: str,
    bands: list[str],
    out_hw: tuple[int, int],
    output_dir: Path,
    cache_dir: Path | None,
    workers: int,
    skip_existing: bool,
    dry_run: bool,
) -> None:
    timestamps = _parse_timestamps(demand_path)
    log.info(
        "Demand: %d unique timestamps | satellite=%s | bands=%s | workers=%d",
        len(timestamps),
        satellite,
        bands,
        workers,
    )

    if dry_run:
        log.info("[dry-run] would fetch %d × %d = %d frames", len(timestamps), len(bands), len(timestamps) * len(bands))
        for dt in timestamps[:5]:
            for band in bands:
                log.info("  %s  %s  → %s", dt.isoformat(), band, _out_path(output_dir, dt, band))
        if len(timestamps) > 5:
            log.info("  ... (%d more)", len(timestamps) - 5)
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "manifest.parquet"

    records: list[dict] = []
    tasks = [(dt, band) for dt in timestamps for band in bands]

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {
            pool.submit(
                _fetch_one, dt, satellite, band, out_hw, output_dir, cache_dir, skip_existing
            ): (dt, band)
            for dt, band in tasks
        }
        done, total = 0, len(futs)
        for fut in as_completed(futs):
            done += 1
            try:
                rec = fut.result()
            except Exception as exc:
                dt, band = futs[fut]
                log.error("Error fetching %s %s: %s", dt, band, exc)
                rec = {"timestamp": dt.isoformat(), "band": band, "path": "", "status": "error"}
            records.append(rec)
            if done % 10 == 0 or done == total:
                ok = sum(1 for r in records if r["status"] == "ok")
                cached = sum(1 for r in records if r["status"] == "cached")
                missing = sum(1 for r in records if r["status"] in ("missing", "error"))
                log.info("[%d/%d] ok=%d cached=%d missing/err=%d", done, total, ok, cached, missing)

    # 追加写入 manifest（保留历史记录）
    df_new = pd.DataFrame(records)
    df_new["timestamp"] = pd.to_datetime(df_new["timestamp"], utc=True)
    if manifest_path.exists():
        df_old = pd.read_parquet(manifest_path)
        df_all = (
            pd.concat([df_old, df_new], ignore_index=True)
            .drop_duplicates(subset=["timestamp", "band"], keep="last")
            .sort_values("timestamp")
        )
    else:
        df_all = df_new.sort_values("timestamp")
    df_all.to_parquet(manifest_path, index=False)

    ok = (df_new["status"] == "ok").sum()
    cached = (df_new["status"] == "cached").sum()
    missing = df_new["status"].isin(["missing", "error"]).sum()
    log.info(
        "Done. ok=%d  cached=%d  missing/error=%d  manifest=%s",
        ok, cached, missing, manifest_path,
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

_SATELLITE_CHOICES = ["himawari", "goes16", "goes17", "goes18"]

_DEFAULT_BANDS = {
    "himawari": ["B13"],
    "goes16": ["C13"],
    "goes17": ["C13"],
    "goes18": ["C13"],
}

_DEFAULT_OUT_DIRS = {
    "himawari": "/data/raw/himawari",
    "goes16": "/data/raw/goes16",
    "goes17": "/data/raw/goes17",
    "goes18": "/data/raw/goes18",
}


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="按需拉取 GOES / Himawari 卫星数据并存入 /data/raw/",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument(
        "--satellite", "-s",
        required=True,
        choices=_SATELLITE_CHOICES,
        help="目标卫星: himawari / goes16 / goes17 / goes18",
    )
    p.add_argument(
        "--demand", "-d",
        required=True,
        type=Path,
        help="需求时间序列文件（parquet），必须包含 'timestamp' 列",
    )
    p.add_argument(
        "--bands", "-b",
        nargs="+",
        default=None,
        metavar="BAND",
        help="波段列表，如 --bands B13  或  --bands C13 C08。"
             "默认: Himawari→B13，GOES→C13",
    )
    p.add_argument(
        "--out-hw",
        nargs=2,
        type=int,
        default=[1000, 1000],
        metavar=("H", "W"),
        help="输出图像分辨率（高×宽），默认 1000 1000",
    )
    p.add_argument(
        "--output", "-o",
        type=Path,
        default=None,
        help="输出根目录，默认按卫星自动选择（/data/raw/<satellite>）",
    )
    p.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        metavar="DIR",
        help="原始段文件缓存目录，不指定则使用临时目录（下载后删除）",
    )
    p.add_argument(
        "--workers", "-w",
        type=int,
        default=4,
        metavar="N",
        help="并发线程数，默认 4",
    )
    p.add_argument(
        "--skip-existing",
        action="store_true",
        help="已存在的 .npy 文件跳过不重复下载",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="只打印将要下载的文件列表，不实际下载",
    )
    p.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="日志级别，默认 INFO",
    )
    return p


def main(argv: list[str] | None = None) -> None:
    parser = _build_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=args.log_level,
        format="%(asctime)s %(levelname)s %(name)s — %(message)s",
        datefmt="%H:%M:%S",
    )

    # 确认需求文件存在
    if not args.demand.exists():
        parser.error(f"demand file not found: {args.demand}")

    satellite = args.satellite
    bands = args.bands if args.bands else _DEFAULT_BANDS[satellite]
    out_hw = tuple(args.out_hw)  # type: ignore[arg-type]
    output_dir = args.output if args.output else Path(_DEFAULT_OUT_DIRS[satellite])

    run(
        demand_path=args.demand,
        satellite=satellite,
        bands=bands,
        out_hw=out_hw,
        output_dir=output_dir,
        cache_dir=args.cache_dir,
        workers=args.workers,
        skip_existing=args.skip_existing,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
