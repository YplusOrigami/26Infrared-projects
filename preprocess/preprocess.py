#!/usr/bin/env python3
"""
Data preprocessing pipeline: raw satellite data → Zarr + Parquet.

Usage examples
--------------
# Digital Typhoon, typhoon-centered crop, 256×256, 1-hour cadence
python preprocess/preprocess.py \
    --dataset digital_typhoon \
    --crop-mode typhoon \
    --spatial 256 \
    --temporal 1h

# Digital Typhoon, region crop (West Pacific), 128×128, 3-hour cadence
python preprocess/preprocess.py \
    --dataset digital_typhoon \
    --crop-mode region \
    --region west_pacific \
    --spatial 128 \
    --temporal 3h

# Show available regions
python preprocess/preprocess.py --list-regions
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

# ── Project paths ─────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT    = PROJECT_ROOT / "data"
RAW_ROOT     = DATA_ROOT / "raw"
PROCESSED_ROOT = DATA_ROOT / "processed"

sys.path.insert(0, str(PROJECT_ROOT))

from preprocess.crop_modes import (
    REGIONS, CoverageError, CropMode, apply_crop
)
from preprocess.resample import (
    SPATIAL_PRESETS, TEMPORAL_PRESETS, resample_sequence, spatial_hw
)
from preprocess.writers.zarr_parquet import StreamingWriter

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ── Dataset registry ──────────────────────────────────────────────────────────

DATASET_REGISTRY: dict[str, dict] = {
    "digital_typhoon": {
        "raw_subdir": "digital_typhoon",
        "src_interval_h": 1.0,
        "src_resolution_km": 5.0,
        "native_hw": (512, 512),
    },
    # Future entries:
    # "goes16":  { "raw_subdir": "goes16",  "src_interval_h": 0.1667, ... },
    # "fy4a":    { "raw_subdir": "fy4a",    "src_interval_h": 0.25,   ... },
}


def auto_detect_dataset(raw_dir: Path) -> str | None:
    """Try to identify which dataset is in raw_dir by probing known layouts."""
    from preprocess.readers import digital_typhoon
    if digital_typhoon.detect(raw_dir):
        return "digital_typhoon"
    return None


# ── Per-dataset pipeline functions ───────────────────────────────────────────

def process_digital_typhoon(
    raw_dir: Path,
    out_dir: Path,
    crop_mode: CropMode,
    region: str | None,
    target_h: int,
    target_w: int,
    target_interval_h: float,
    src_interval_h: float,
    src_resolution_km: float,
    overwrite: bool,
) -> None:
    from preprocess.readers.digital_typhoon import load_metadata, load_image

    meta_df = load_metadata(raw_dir)
    log.info("Loaded metadata: %d frames across %d typhoons",
             len(meta_df), meta_df["id"].nunique())

    out_dir.mkdir(parents=True, exist_ok=True)
    coverage_errors = 0
    total_written = 0

    # Process typhoon-by-typhoon so sequences stay contiguous in Zarr.
    # We do a two-pass approach: first count output frames, then stream-write.
    # For large datasets a single pass with append is more memory-efficient,
    # so we use StreamingWriter with a pre-estimated frame count.
    estimated_frames = _estimate_output_frames(
        meta_df, src_interval_h, target_interval_h, crop_mode, region,
        src_resolution_km
    )
    log.info("Estimated output frames: %d", estimated_frames)

    writer = StreamingWriter(
        out_dir=out_dir,
        height=target_h,
        width=target_w,
        total_frames=max(estimated_frames, 1),
        overwrite=overwrite,
    )

    for typhoon_id, group in meta_df.groupby("id", sort=True):
        group = group.sort_values("timestamp").reset_index(drop=True)
        timestamps = group["timestamp"].tolist()
        images_raw: list = []

        for _, row in group.iterrows():
            h5_path = row["abs_image_path"]
            if not h5_path.exists():
                log.warning("Missing file: %s", h5_path)
                images_raw.append(None)
                continue
            images_raw.append(load_image(h5_path))

        # Fill missing frames with linear interpolation from neighbours
        images_raw = _fill_missing(images_raw)
        if all(img is None for img in images_raw):
            log.warning("Typhoon %s: all frames missing, skipping.", typhoon_id)
            continue

        # Temporal resampling
        valid = [(t, img) for t, img in zip(timestamps, images_raw) if img is not None]
        if not valid:
            continue
        v_times, v_imgs = zip(*valid)
        v_times, v_imgs = list(v_times), list(v_imgs)

        if abs(target_interval_h - src_interval_h) > 1e-6:
            v_times, v_imgs = resample_sequence(
                v_times, v_imgs, src_interval_h, target_interval_h
            )

        # Crop + write
        seq_written = 0
        for ts, img in zip(v_times, v_imgs):
            row_meta = group[group["timestamp"] == ts]
            center_lat = float(row_meta["lat"].iloc[0]) if len(row_meta) else 0.0
            center_lon = float(row_meta["lon"].iloc[0]) if len(row_meta) else 0.0

            try:
                result = apply_crop(
                    img,
                    mode=crop_mode,
                    target_h=target_h,
                    target_w=target_w,
                    center_lat=center_lat,
                    center_lon=center_lon,
                    region=region,
                    dataset_name="digital_typhoon",
                    src_resolution_km=src_resolution_km,
                )
            except CoverageError as e:
                log.error("Coverage error – typhoon %s @ %s: %s", typhoon_id, ts, e)
                coverage_errors += 1
                continue

            meta_record = {
                "typhoon_id": typhoon_id,
                "timestamp": ts.isoformat(),
                "lat": center_lat,
                "lon": center_lon,
                "pressure": float(row_meta["pressure"].iloc[0]) if len(row_meta) else float("nan"),
                "wind":     float(row_meta["wind"].iloc[0])     if len(row_meta) else float("nan"),
                "grade":    int(row_meta["grade"].iloc[0])      if len(row_meta) else -1,
                "interpolated": bool(row_meta["interpolated"].iloc[0]) if len(row_meta) else False,
                "crop_mode": crop_mode,
                "region":    region or "",
                "height":    target_h,
                "width":     target_w,
            }
            writer.add(result.image, meta_record)
            seq_written += 1

        total_written += seq_written

    writer.close()

    if coverage_errors:
        log.warning("%d frames skipped due to coverage errors.", coverage_errors)
    log.info("Done. %d frames written to %s", total_written, out_dir)


def _estimate_output_frames(
    meta_df: pd.DataFrame,
    src_interval_h: float,
    target_interval_h: float,
    crop_mode: CropMode,
    region: str | None,
    src_resolution_km: float,
) -> int:
    n_src = len(meta_df)
    if target_interval_h >= src_interval_h:
        ratio = src_interval_h / target_interval_h
    else:
        ratio = src_interval_h / target_interval_h
    return max(1, int(n_src * ratio * 1.05))  # 5% headroom


def _fill_missing(images: list) -> list:
    """Replace None entries with linear interpolation from nearest valid neighbours."""
    n = len(images)
    result = list(images)
    for i in range(n):
        if result[i] is None:
            # find prev and next valid
            prev_i = next((j for j in range(i - 1, -1, -1) if result[j] is not None), None)
            next_i = next((j for j in range(i + 1, n) if result[j] is not None), None)
            if prev_i is not None and next_i is not None:
                alpha = (i - prev_i) / (next_i - prev_i)
                result[i] = ((1 - alpha) * result[prev_i] + alpha * result[next_i]).astype("float32")
            elif prev_i is not None:
                result[i] = result[prev_i]
            elif next_i is not None:
                result[i] = result[next_i]
    return result


# ── CLI ───────────────────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="preprocess",
        description="Convert raw satellite datasets to Zarr + Parquet.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    p.add_argument(
        "--dataset", "-d",
        choices=list(DATASET_REGISTRY.keys()) + ["auto"],
        default="auto",
        help="Dataset to process. 'auto' detects from raw directory (default).",
    )
    p.add_argument(
        "--raw-dir",
        type=Path,
        default=None,
        help="Path to raw data directory. Defaults to data/raw/<dataset>/",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output directory. Defaults to data/processed/<dataset>/",
    )
    p.add_argument(
        "--crop-mode", "-c",
        choices=["typhoon", "region", "global"],
        default="typhoon",
        help=(
            "typhoon: typhoon-centered crop (Digital Typhoon native); "
            "region: crop to a pre-defined geographic tile; "
            "global: full-disk pass-through (fixed-grid datasets only)."
        ),
    )
    p.add_argument(
        "--region", "-r",
        choices=list(REGIONS.keys()),
        default=None,
        help="Geographic region to crop to (required when --crop-mode region).",
    )
    p.add_argument(
        "--spatial", "-s",
        choices=list(SPATIAL_PRESETS.keys()),
        default="256",
        help="Target image resolution preset (default: 256).",
    )
    p.add_argument(
        "--temporal", "-t",
        choices=list(TEMPORAL_PRESETS.keys()),
        default="1h",
        help="Target temporal cadence preset (default: 1h).",
    )
    p.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing output if present.",
    )
    p.add_argument(
        "--list-regions",
        action="store_true",
        help="Print available region names and exit.",
    )
    p.add_argument(
        "--list-datasets",
        action="store_true",
        help="Print supported dataset names and exit.",
    )
    return p


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.list_regions:
        print("Available regions:")
        for name, (lat0, lat1, lon0, lon1) in REGIONS.items():
            print(f"  {name:<20}  lat {lat0:+.0f}–{lat1:+.0f}  lon {lon0:.0f}–{lon1:.0f}")
        return

    if args.list_datasets:
        print("Supported datasets:")
        for name, cfg in DATASET_REGISTRY.items():
            print(f"  {name:<20}  src_interval={cfg['src_interval_h']}h  "
                  f"native_hw={cfg['native_hw']}")
        return

    # Resolve dataset
    dataset = args.dataset
    raw_dir = args.raw_dir

    if dataset == "auto":
        if raw_dir is None:
            # Try each known dataset
            detected = None
            for name, cfg in DATASET_REGISTRY.items():
                candidate = RAW_ROOT / cfg["raw_subdir"]
                det = auto_detect_dataset(candidate)
                if det:
                    detected = det
                    raw_dir = candidate
                    break
            if detected is None:
                log.error("Could not auto-detect a dataset in %s. "
                          "Specify --dataset explicitly.", RAW_ROOT)
                sys.exit(1)
            dataset = detected
        else:
            detected = auto_detect_dataset(raw_dir)
            if detected is None:
                log.error("Could not auto-detect dataset format in %s.", raw_dir)
                sys.exit(1)
            dataset = detected

    cfg = DATASET_REGISTRY[dataset]
    if raw_dir is None:
        raw_dir = RAW_ROOT / cfg["raw_subdir"]

    out_dir = args.out_dir or (PROCESSED_ROOT / dataset)

    # Resolve spatial / temporal presets
    native_h, native_w = cfg["native_hw"]
    target_h, target_w = spatial_hw(args.spatial, native_h, native_w)

    target_interval_h = TEMPORAL_PRESETS[args.temporal]
    src_interval_h    = cfg["src_interval_h"]
    if target_interval_h < 0:                # "native"
        target_interval_h = src_interval_h

    crop_mode: CropMode = args.crop_mode
    region = args.region

    if crop_mode == "region" and region is None:
        parser.error("--region is required when --crop-mode region")

    log.info("Dataset      : %s", dataset)
    log.info("Raw dir      : %s", raw_dir)
    log.info("Output dir   : %s", out_dir)
    log.info("Crop mode    : %s%s", crop_mode,
             f" ({region})" if region else "")
    log.info("Spatial      : %s → %dx%d", args.spatial, target_h, target_w)
    log.info("Temporal     : %s → %.1fh  (src=%.1fh)",
             args.temporal, target_interval_h, src_interval_h)

    if dataset == "digital_typhoon":
        process_digital_typhoon(
            raw_dir=raw_dir,
            out_dir=out_dir,
            crop_mode=crop_mode,
            region=region,
            target_h=target_h,
            target_w=target_w,
            target_interval_h=target_interval_h,
            src_interval_h=src_interval_h,
            src_resolution_km=cfg["src_resolution_km"],
            overwrite=args.overwrite,
        )
    else:
        log.error("No pipeline implemented for dataset '%s' yet.", dataset)
        sys.exit(1)


if __name__ == "__main__":
    main()
