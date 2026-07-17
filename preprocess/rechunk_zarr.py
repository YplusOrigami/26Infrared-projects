#!/usr/bin/env python3
"""
Rechunk images.zarr from (20,1,256,256) to (1,1,256,256) and move it to the
correct location (data/processed/digital_typhoon/), fixing the accidental
double-processed/ nesting created during the original preprocessing run.

What this script does
---------------------
1. Reads the existing zarr at data/processed/processed/digital_typhoon/images.zarr
2. Copies it to data/processed/digital_typhoon/images.zarr with chunk=(1,1,256,256)
3. Copies metadata.parquet to data/processed/digital_typhoon/metadata.parquet
4. Updates data/benchmark/typhoon_prediction/config.yaml to point at the new path
5. Prints instructions to remove the old directory (does NOT delete automatically)

Run
---
    python3 preprocess/rechunk_zarr.py

After verifying the output, remove the old data manually:
    rm -rf data/processed/processed/
"""

from __future__ import annotations

import shutil
import sys
import time
from pathlib import Path

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent

SRC_DIR  = PROJECT_ROOT / "data" / "processed" / "processed" / "digital_typhoon"
DST_DIR  = PROJECT_ROOT / "data" / "processed" / "digital_typhoon"
CFG_PATH = PROJECT_ROOT / "data" / "benchmark" / "typhoon_prediction" / "config.yaml"

SRC_ZARR = SRC_DIR / "images.zarr"
DST_ZARR = DST_DIR / "images.zarr"
SRC_META = SRC_DIR / "metadata.parquet"
DST_META = DST_DIR / "metadata.parquet"


def _fmt(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    return f"{m}m{s:02d}s" if m else f"{s}s"


def rechunk(src: Path, dst: Path, overwrite: bool = False) -> None:
    import zarr

    print(f"Source : {src}")
    print(f"Dest   : {dst}")

    src_arr = zarr.open(src, mode="r")
    N, C, H, W = src_arr.shape
    new_chunks = (1, C, H, W)
    print(f"Shape  : {src_arr.shape}  dtype={src_arr.dtype}")
    print(f"Chunks : {src_arr.chunks}  →  {new_chunks}")
    print(f"Frames : {N:,}")

    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        if not overwrite:
            print(f"\nDestination already exists: {dst}")
            ans = input("Overwrite? [y/N] ").strip().lower()
            if ans != "y":
                print("Aborted.")
                sys.exit(0)
        print(f"Removing existing {dst} ...")
        shutil.rmtree(dst)

    from numcodecs import Blosc
    compressor = Blosc(cname="zstd", clevel=3, shuffle=Blosc.BITSHUFFLE)

    dst_arr = zarr.open_array(
        str(dst),
        mode="w",
        shape=src_arr.shape,
        chunks=new_chunks,
        dtype=src_arr.dtype,
        zarr_format=2,
        compressor=compressor,
    )

    BATCH = 200  # frames per write batch — balances memory and progress granularity
    t0 = time.time()
    written = 0

    print(f"\nRechunking {N:,} frames in batches of {BATCH}...")
    for start in range(0, N, BATCH):
        end = min(start + BATCH, N)
        dst_arr[start:end] = np.asarray(src_arr[start:end])
        written += end - start

        elapsed = time.time() - t0
        rate    = written / elapsed
        eta     = (N - written) / rate if rate > 0 else 0
        pct     = written / N * 100
        bar_w   = 40
        filled  = int(bar_w * written / N)
        bar     = "█" * filled + "░" * (bar_w - filled)
        print(
            f"\r  [{bar}] {pct:5.1f}%  {written:>7,}/{N:,}  "
            f"{rate:.0f} fr/s  ETA {_fmt(eta)}   ",
            end="", flush=True,
        )

    total = time.time() - t0
    print(f"\n  Done in {_fmt(total)}  ({N/total:.0f} fr/s avg)")


def copy_metadata(src: Path, dst: Path) -> None:
    print(f"\nCopying metadata.parquet ...")
    shutil.copy2(src, dst)
    print(f"  {src}  →  {dst}")


def update_config(cfg_path: Path, new_processed_dir: Path) -> None:
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)

    old = cfg.get("processed_dir", "")
    cfg["processed_dir"] = str(new_processed_dir)

    with open(cfg_path, "w") as f:
        yaml.dump(cfg, f, default_flow_style=False, allow_unicode=True)

    print(f"\nUpdated {cfg_path}")
    print(f"  processed_dir: {old}")
    print(f"             →  {new_processed_dir}")


def main() -> None:
    # Sanity checks
    if not SRC_ZARR.exists():
        print(f"ERROR: source zarr not found: {SRC_ZARR}")
        sys.exit(1)
    if not SRC_META.exists():
        print(f"ERROR: source metadata not found: {SRC_META}")
        sys.exit(1)

    print("=" * 60)
    print("  rechunk_zarr.py")
    print("=" * 60)

    rechunk(SRC_ZARR, DST_ZARR, overwrite="--overwrite" in sys.argv)
    copy_metadata(SRC_META, DST_META)
    update_config(CFG_PATH, DST_DIR)

    print("\n" + "=" * 60)
    print("  All done.")
    print("=" * 60)
    print(f"""
Verify the output looks correct, then remove the old data:

    rm -rf {SRC_DIR.parent}

(This script never deletes anything automatically.)
""")


if __name__ == "__main__":
    main()
