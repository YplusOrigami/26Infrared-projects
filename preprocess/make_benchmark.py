#!/usr/bin/env python3
"""
Build benchmark split files from processed Zarr + Parquet data.

Reads:  data/processed/<dataset>/metadata.parquet
Writes: data/benchmark/<preset>/
            config.yaml          -- preset parameters (for reproducibility)
            train.parquet        -- frame indices for training
            val.parquet          -- frame indices for validation
            test.parquet         -- frame indices for test

Each output parquet contains columns: frame_idx, typhoon_id, timestamp, ...
(a subset of the full metadata). Models load images by indexing zarr with frame_idx.

Usage examples
--------------
# Auto-detect dataset, use typhoon_prediction preset (default)
python preprocess/make_benchmark.py

# Explicitly specify preset and dataset
python preprocess/make_benchmark.py --preset typhoon_prediction --dataset digital_typhoon

# Override output directory
python preprocess/make_benchmark.py --out-dir data/benchmark/my_split

# List available presets
python preprocess/make_benchmark.py --list-presets

# Build Himawari full-disk typhoon trajectory benchmark (single-band B13)
python preprocess/make_benchmark.py --preset typhoon_trajectory

# Build Himawari full-disk typhoon trajectory benchmark (multi-band)
python preprocess/make_benchmark.py --preset typhoon_trajectory --mode multiband
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT    = PROJECT_ROOT / "data"
PROCESSED_ROOT = DATA_ROOT / "processed"
BENCHMARK_ROOT = DATA_ROOT / "benchmark"

sys.path.insert(0, str(PROJECT_ROOT))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ── Preset registry ───────────────────────────────────────────────────────────
#
# Each preset is a dict with:
#   description   str    human-readable description
#   datasets      list   which processed datasets this preset can use
#   split_fn      str    name of the split function to call (defined below)
#   params        dict   keyword arguments forwarded to the split function
#
PRESET_REGISTRY: dict[str, dict] = {
    "typhoon_prediction": {
        "description": (
            "Typhoon-ID stratified-by-year random split on Western Pacific typhoon sequences. "
            "Within each calendar year typhoons are randomly assigned to train/val/test, "
            "so all three splits cover the full range of years and months. "
            "Input: 6 frames (6 h), Predict: up to 12 frames (12 h)."
        ),
        "datasets": ["digital_typhoon"],
        "split_fn": "split_typhoon_prediction",
        "params": {
            "input_frames":   6,
            "predict_frames": 12,
            "val_ratio":  0.15,
            "test_ratio": 0.15,
            "seed":       42,
        },
    },
    "typhoon_trajectory": {
        "description": (
            "Himawari-8/9 full-disk B13 (10.4 µm) frames aligned to Digital Typhoon "
            "track metadata.  Each frame is a 1000×1000 px brightness-temperature image "
            "(float32, Kelvin) downloaded from the NOAA open S3 bucket.  "
            "Two modes: 'singleband' stores (N,1,H,W); 'multiband' stores (N,C,H,W) "
            "for bands B07 B08 B09 B10 B11 B12 B13 B14 B15 B16.  "
            "Typhoon-ID stratified-by-year random split; all splits cover the Himawari era (2015+). "
            "Frames missing on S3 are skipped."
        ),
        "datasets": ["digital_typhoon"],
        "split_fn": "split_typhoon_trajectory",
        "params": {
            "out_hw":       (1000, 1000),
            "mode":         "singleband",   # or "multiband"
            "multiband_bands": ["B07", "B08", "B09", "B10", "B11",
                                "B12", "B13", "B14", "B15", "B16"],
            "val_ratio":  0.15,
            "test_ratio": 0.15,
            "seed":       42,
            "himawari_cache_dir": None,   # set to a Path str to cache HSD files
        },
    },
    # Future presets:
    # "convection_nowcast": { ... },
    # "global_heatwave":    { ... },
}


# ── Split functions ───────────────────────────────────────────────────────────

def stratified_typhoon_split(
    meta: pd.DataFrame,
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Assign each typhoon_id to train / val / test using year-stratified random split.

    Within each calendar year typhoon IDs are randomly shuffled then proportionally
    assigned so that all three splits see the full range of years and months,
    rather than one split owning an entire era.

    Returns three arrays of typhoon_ids.
    """
    rng = np.random.default_rng(seed)

    meta = meta.copy()
    meta["timestamp"] = pd.to_datetime(meta["timestamp"])
    meta["year"] = meta["timestamp"].dt.year

    # One row per typhoon: year = year of first frame
    tid_year = (
        meta.sort_values("timestamp")
        .groupby("typhoon_id", sort=False)["year"]
        .first()
        .reset_index()
    )

    train_ids, val_ids, test_ids = [], [], []
    for year, grp in tid_year.groupby("year"):
        ids = grp["typhoon_id"].tolist()
        rng.shuffle(ids)
        n = len(ids)
        n_test = max(1, round(n * test_ratio)) if n >= 3 else 0
        n_val  = max(1, round(n * val_ratio))  if n >= 3 else 0
        # ensure we don't exhaust the list
        n_test = min(n_test, n)
        n_val  = min(n_val,  n - n_test)
        test_ids.extend(ids[:n_test])
        val_ids.extend(ids[n_test : n_test + n_val])
        train_ids.extend(ids[n_test + n_val :])

    return np.array(train_ids), np.array(val_ids), np.array(test_ids)


def _log_split_summary(
    label: str, df: pd.DataFrame
) -> None:
    if len(df) == 0:
        log.info("  %s: 0 frames", label)
        return
    years = sorted(df["year"].unique())
    log.info("  %s: %d frames, %d typhoons, years %d–%d (all: %s)",
             label, len(df), df["typhoon_id"].nunique(),
             years[0], years[-1], years)


def split_typhoon_prediction(
    meta: pd.DataFrame,
    input_frames: int,
    predict_frames: int,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split Digital Typhoon metadata into train / val / test.

    Typhoons are assigned to splits using a year-stratified random shuffle so
    all three splits cover the full range of calendar years and typhoon seasons.
    Only sequences long enough to form at least one prediction window are kept.

    Returns three DataFrames with columns:
        frame_idx, typhoon_id, timestamp, lat, lon, pressure, wind, grade, year
    """
    min_len = input_frames + predict_frames

    meta = meta.copy()
    meta["timestamp"] = pd.to_datetime(meta["timestamp"])
    meta["year"] = meta["timestamp"].dt.year

    # Drop sequences too short to form any window
    seq_lengths = meta.groupby("typhoon_id")["frame_idx"].count()
    valid_ids = seq_lengths[seq_lengths >= min_len].index
    n_dropped = meta["typhoon_id"].nunique() - len(valid_ids)
    if n_dropped:
        log.info("Dropped %d sequences shorter than %d frames.", n_dropped, min_len)
    meta = meta[meta["typhoon_id"].isin(valid_ids)].reset_index(drop=True)

    train_ids, val_ids, test_ids = stratified_typhoon_split(meta, val_ratio, test_ratio, seed)
    log.info("Typhoon assignment: train=%d  val=%d  test=%d",
             len(train_ids), len(val_ids), len(test_ids))

    keep_cols = ["frame_idx", "typhoon_id", "timestamp", "lat", "lon",
                 "pressure", "wind", "grade", "year"]
    keep_cols = [c for c in keep_cols if c in meta.columns]

    train = meta[meta["typhoon_id"].isin(train_ids)][keep_cols].reset_index(drop=True)
    val   = meta[meta["typhoon_id"].isin(val_ids)][keep_cols].reset_index(drop=True)
    test  = meta[meta["typhoon_id"].isin(test_ids)][keep_cols].reset_index(drop=True)

    log.info("Split summary:")
    _log_split_summary("train", train)
    _log_split_summary("val  ", val)
    _log_split_summary("test ", test)

    return train, val, test


def split_typhoon_trajectory(
    meta: pd.DataFrame,
    out_dir: Path,
    processed_dir: Path,
    out_hw: tuple[int, int],
    mode: str,
    multiband_bands: list[str],
    val_ratio: float,
    test_ratio: float,
    seed: int,
    himawari_cache_dir: str | None,
    overwrite: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Build typhoon_trajectory benchmark by fetching Himawari full-disk B13 frames.

    Pipeline
    --------
    Digital Typhoon metadata (timestamp, typhoon_id, lat, lon, pressure, grade)
        → snap timestamp to nearest 10-min Himawari cadence
        → download Himawari HSD segments from S3 (noaa-himawari8/9, anonymous)
        → extract B13 (10.4 µm) brightness temperature via satpy
        → resize to out_hw via block-averaging (block=5 for 5500→1000)
        → write to images.zarr  shape (N, 1, H, W) [singleband]
                             or (N, C, H, W) [multiband, C = len(multiband_bands)]
        → write metadata.parquet with frame_idx
        → year-based train/val/test split

    Frames where Himawari S3 data is missing are silently skipped.

    Parameters
    ----------
    meta              : Digital Typhoon metadata DataFrame (from processed/metadata.parquet)
    out_dir           : benchmark output directory (benchmark/typhoon_trajectory/)
    processed_dir     : not used directly; kept for API symmetry
    out_hw            : (height, width) of resized output frames
    mode              : 'singleband' (B13 only) or 'multiband'
    multiband_bands   : AHI band list for multiband mode
    val_ratio         : fraction of typhoons assigned to val (year-stratified)
    test_ratio        : fraction of typhoons assigned to test (year-stratified)
    seed              : random seed for reproducibility
    himawari_cache_dir: optional local directory for caching downloaded .DAT.bz2 files
    overwrite         : passed through from CLI
    """
    from preprocess.himawari_s3 import fetch_b13_fulldisc, fetch_b13_multibands
    import numcodecs

    if mode not in ("singleband", "multiband"):
        raise ValueError(f"mode must be 'singleband' or 'multiband', got {mode!r}")

    bands = multiband_bands if mode == "multiband" else ["B13"]
    n_channels = len(bands)

    cache_dir = Path(himawari_cache_dir) if himawari_cache_dir else None

    # ── Prepare metadata ──────────────────────────────────────────────────────
    meta = meta.copy()
    meta["timestamp"] = pd.to_datetime(meta["timestamp"], utc=True)
    meta["year"] = meta["timestamp"].dt.year

    # Himawari-8 launched 2015-07; filter to its operational era
    meta = meta[meta["year"] >= 2015].reset_index(drop=True)
    log.info("Frames in Himawari era (≥2015): %d", len(meta))

    keep_meta_cols = ["typhoon_id", "timestamp", "lat", "lon", "pressure", "grade", "year"]
    keep_meta_cols = [c for c in keep_meta_cols if c in meta.columns]

    # ── Set up Zarr store (pre-allocate with upper bound, trim later) ─────────
    zarr_dir = out_dir / "images.zarr"
    if zarr_dir.exists() and not overwrite:
        log.error("images.zarr already exists at %s. Use --overwrite.", zarr_dir)
        sys.exit(1)
    if zarr_dir.exists() and overwrite:
        import shutil
        shutil.rmtree(zarr_dir)

    import zarr
    compressor = numcodecs.Blosc(cname="zstd", clevel=3, shuffle=numcodecs.Blosc.BITSHUFFLE)
    h, w = out_hw
    n_upper = len(meta)   # we'll trim to actual written count

    store = zarr.open(
        str(zarr_dir),
        mode="w",
        shape=(n_upper, n_channels, h, w),
        chunks=(20, n_channels, h, w),
        dtype="float32",
        compressor=compressor,
        zarr_format=2,
    )

    # ── Fetch and write frames ─────────────────────────────────────────────────
    records: list[dict] = []
    frame_idx = 0
    skipped = 0

    for _, row in meta.iterrows():
        dt = row["timestamp"].to_pydatetime()

        if mode == "singleband":
            arr = fetch_b13_fulldisc(dt, out_hw=out_hw, cache_dir=cache_dir)
        else:
            arr = fetch_b13_multibands(dt, bands=bands, out_hw=out_hw, cache_dir=cache_dir)

        if arr is None:
            skipped += 1
            if skipped <= 5 or skipped % 100 == 0:
                log.info("Skipped (S3 missing): %s  [total skipped: %d]",
                         dt.isoformat(), skipped)
            continue

        # arr shape: (H, W) for singleband or (C, H, W) for multiband
        if arr.ndim == 2:
            arr = arr[np.newaxis, :, :]   # → (1, H, W)

        store[frame_idx : frame_idx + 1] = arr[np.newaxis]   # → (1, C, H, W)

        rec = {c: row[c] for c in keep_meta_cols}
        rec["frame_idx"] = frame_idx
        records.append(rec)
        frame_idx += 1

        if frame_idx % 100 == 0:
            log.info("Written %d frames  (skipped %d)...", frame_idx, skipped)

    log.info("Done: %d frames written, %d skipped.", frame_idx, skipped)

    if frame_idx == 0:
        log.error("No frames were written — check S3 connectivity and satpy installation.")
        sys.exit(1)

    # Trim zarr to actual size (resize in-place)
    store.resize((frame_idx, n_channels, h, w))

    # Write metadata.parquet inside the benchmark dir
    df = pd.DataFrame(records)
    df.to_parquet(out_dir / "metadata.parquet", index=False)
    log.info("metadata.parquet: %d rows", len(df))

    # ── Stratified-by-year random split ───────────────────────────────────────
    train_ids, val_ids, test_ids = stratified_typhoon_split(df, val_ratio, test_ratio, seed)
    log.info("Typhoon assignment: train=%d  val=%d  test=%d",
             len(train_ids), len(val_ids), len(test_ids))

    train = df[df["typhoon_id"].isin(train_ids)].reset_index(drop=True)
    val   = df[df["typhoon_id"].isin(val_ids)].reset_index(drop=True)
    test  = df[df["typhoon_id"].isin(test_ids)].reset_index(drop=True)

    log.info("Split summary:")
    _log_split_summary("train", train)
    _log_split_summary("val  ", val)
    _log_split_summary("test ", test)

    return train, val, test


# dispatch table: split_fn string → callable
SPLIT_FNS = {
    "split_typhoon_prediction": split_typhoon_prediction,
    "split_typhoon_trajectory": split_typhoon_trajectory,
}


# ── Auto-detect ───────────────────────────────────────────────────────────────

def auto_detect_dataset(processed_root: Path) -> str | None:
    """Return dataset name if exactly one processed dataset directory exists."""
    candidates = [
        d.name for d in processed_root.iterdir()
        if d.is_dir() and (d / "metadata.parquet").exists()
    ]
    if len(candidates) == 1:
        return candidates[0]
    if len(candidates) > 1:
        log.warning("Multiple processed datasets found: %s. "
                    "Specify --dataset explicitly.", candidates)
    return None


def auto_detect_preset(dataset: str) -> str | None:
    """Return the first preset compatible with the given dataset."""
    for name, cfg in PRESET_REGISTRY.items():
        if dataset in cfg["datasets"]:
            return name
    return None


# ── Main pipeline ─────────────────────────────────────────────────────────────

# Presets whose split_fn takes extra context args (out_dir, processed_dir, overwrite).
# These presets write images.zarr themselves rather than only splitting a parquet.
_SELF_WRITING_PRESETS = {"typhoon_trajectory"}


def run(
    dataset: str,
    preset: str,
    processed_dir: Path,
    out_dir: Path,
    overwrite: bool,
    extra_params: dict | None = None,
) -> None:
    """
    Parameters
    ----------
    extra_params : optional overrides merged into cfg['params'] (e.g. mode, himawari_cache_dir)
    """
    meta_path = processed_dir / "metadata.parquet"
    if not meta_path.exists():
        log.error("metadata.parquet not found at %s", meta_path)
        sys.exit(1)

    cfg = PRESET_REGISTRY[preset]
    if dataset not in cfg["datasets"]:
        log.error(
            "Preset '%s' does not support dataset '%s'. "
            "Supported: %s", preset, dataset, cfg["datasets"]
        )
        sys.exit(1)

    if out_dir.exists() and not overwrite and preset not in _SELF_WRITING_PRESETS:
        log.error(
            "Output directory %s already exists. Use --overwrite to replace.", out_dir
        )
        sys.exit(1)
    out_dir.mkdir(parents=True, exist_ok=True)

    log.info("Loading metadata from %s", meta_path)
    meta = pd.read_parquet(meta_path)
    log.info("  %d frames, %d sequences", len(meta),
             meta["typhoon_id"].nunique() if "typhoon_id" in meta.columns else -1)

    split_fn = SPLIT_FNS[cfg["split_fn"]]
    params = dict(cfg["params"])
    if extra_params:
        params.update(extra_params)

    if preset in _SELF_WRITING_PRESETS:
        # Self-writing presets receive out_dir / processed_dir / overwrite directly
        train, val, test = split_fn(
            meta,
            out_dir=out_dir,
            processed_dir=processed_dir,
            overwrite=overwrite,
            **params,
        )
    else:
        train, val, test = split_fn(meta, **params)

    # Write splits
    train.to_parquet(out_dir / "train.parquet", index=False)
    val.to_parquet(out_dir / "val.parquet",   index=False)
    test.to_parquet(out_dir / "test.parquet",  index=False)

    # Write config.yaml for reproducibility
    config = {
        "dataset":        dataset,
        "preset":         preset,
        "description":    cfg["description"],
        "processed_dir":  str(processed_dir),
        "params":         params,
        "split_sizes": {
            "train": len(train),
            "val":   len(val),
            "test":  len(test),
        },
    }
    with open(out_dir / "config.yaml", "w", encoding="utf-8") as f:
        yaml.dump(config, f, allow_unicode=True, sort_keys=False)

    log.info("Benchmark written to %s", out_dir)
    log.info("  train.parquet : %d frames", len(train))
    log.info("  val.parquet   : %d frames", len(val))
    log.info("  test.parquet  : %d frames", len(test))
    log.info("  config.yaml   : OK")


# ── CLI ───────────────────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="make_benchmark",
        description="Build train/val/test benchmark splits from processed data.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--dataset", "-d",
        default=None,
        help="Processed dataset name (e.g. digital_typhoon). Auto-detected if omitted.",
    )
    p.add_argument(
        "--preset", "-p",
        choices=list(PRESET_REGISTRY.keys()),
        default=None,
        help="Benchmark preset. Auto-detected from dataset if omitted.",
    )
    p.add_argument(
        "--processed-dir",
        type=Path,
        default=None,
        help="Path to processed dataset directory. Defaults to data/processed/<dataset>/",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output directory. Defaults to data/benchmark/<preset>/",
    )
    p.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing benchmark output.",
    )
    p.add_argument(
        "--list-presets",
        action="store_true",
        help="Print available presets and exit.",
    )
    p.add_argument(
        "--val-ratio",
        type=float,
        default=None,
        metavar="RATIO",
        help="Fraction of typhoons for validation (default: preset value, typically 0.15).",
    )
    p.add_argument(
        "--test-ratio",
        type=float,
        default=None,
        metavar="RATIO",
        help="Fraction of typhoons for test (default: preset value, typically 0.15).",
    )
    p.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for typhoon-ID split (default: preset value, typically 42).",
    )
    # typhoon_trajectory-specific options
    p.add_argument(
        "--mode",
        choices=["singleband", "multiband"],
        default=None,
        help=(
            "[typhoon_trajectory only] "
            "'singleband' writes B13 only (N,1,H,W); "
            "'multiband' writes B07–B16 (N,10,H,W). Default: singleband."
        ),
    )
    p.add_argument(
        "--himawari-cache-dir",
        type=Path,
        default=None,
        metavar="DIR",
        help=(
            "[typhoon_trajectory only] "
            "Local directory to cache downloaded Himawari .DAT.bz2 segments. "
            "Saves bandwidth on re-runs. Defaults to a temporary directory."
        ),
    )
    return p


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.list_presets:
        print("Available presets:")
        for name, cfg in PRESET_REGISTRY.items():
            print(f"\n  {name}")
            print(f"    datasets : {cfg['datasets']}")
            print(f"    {cfg['description']}")
        return

    # Resolve dataset
    dataset = args.dataset
    if dataset is None:
        dataset = auto_detect_dataset(PROCESSED_ROOT)
        if dataset is None:
            parser.error(
                "Could not auto-detect dataset. "
                "Specify --dataset or run preprocess.py first."
            )
        log.info("Auto-detected dataset: %s", dataset)

    # Resolve preset
    preset = args.preset
    if preset is None:
        preset = auto_detect_preset(dataset)
        if preset is None:
            parser.error(
                f"No preset found for dataset '{dataset}'. "
                f"Specify --preset explicitly."
            )
        log.info("Auto-selected preset: %s", preset)

    processed_dir = args.processed_dir or (PROCESSED_ROOT / dataset)
    out_dir       = args.out_dir or (BENCHMARK_ROOT / preset)

    log.info("Dataset       : %s", dataset)
    log.info("Preset        : %s", preset)
    log.info("Processed dir : %s", processed_dir)
    log.info("Output dir    : %s", out_dir)

    # Collect CLI overrides for preset params
    extra_params: dict = {}
    if args.val_ratio is not None:
        extra_params["val_ratio"] = args.val_ratio
    if args.test_ratio is not None:
        extra_params["test_ratio"] = args.test_ratio
    if args.seed is not None:
        extra_params["seed"] = args.seed
    if args.mode is not None:
        extra_params["mode"] = args.mode
    if args.himawari_cache_dir is not None:
        extra_params["himawari_cache_dir"] = str(args.himawari_cache_dir)

    run(dataset, preset, processed_dir, out_dir, args.overwrite,
        extra_params=extra_params or None)


if __name__ == "__main__":
    main()
