#!/usr/bin/env python3
"""
Offline encoding: raw images → (c_mac, 64, 64) macro features.

Stores fp16, chunk=1, no compression (~52 GB for 198k frames).

Usage
-----
  python models/NeST/encode_macro_features.py
  python models/NeST/encode_macro_features.py \\
      --encoder-ckpt models/checkpoints/NeST/mae_encoder_only.pt \\
      --batch-size 128 --c-mac 32
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import zarr
import yaml
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from models.NeST.model   import MacroEncoder
from models.NeST.dataset import BT_MEAN, BT_STD, META_MEAN, META_STD


def build_parser():
    p = argparse.ArgumentParser()
    p.add_argument("--benchmark-dir", type=Path,
                   default=PROJECT_ROOT / "data" / "benchmark" / "typhoon_prediction")
    p.add_argument("--encoder-ckpt", type=Path,
                   default=PROJECT_ROOT / "models" / "checkpoints" / "NeST" / "mae_encoder_only.pt")
    p.add_argument("--out-zarr", type=Path,
                   default=PROJECT_ROOT / "data" / "processed" / "digital_typhoon" / "macro_features.zarr")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--c-mac",      type=int, default=32)
    p.add_argument("--device",     default="auto")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") \
             if args.device == "auto" else torch.device(args.device)

    cfg_path = args.benchmark_dir / "config.yaml"
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)
    zarr_path = Path(cfg["processed_dir"]) / "images.zarr"
    meta_path = args.benchmark_dir / "train.parquet"

    src    = zarr.open(str(zarr_path), mode="r")
    N_total = src.shape[0]

    # Load lat/lon per frame from metadata
    meta_df = pd.read_parquet(meta_path).sort_values("frame_idx").reset_index(drop=True)
    # Build frame_idx → (lat, lon) array aligned with src indices
    latlon_all = np.zeros((N_total, 2), dtype=np.float32)
    for _, row in meta_df.iterrows():
        fi = int(row["frame_idx"])
        if fi < N_total:
            latlon_all[fi, 0] = float(row["lat"])
            latlon_all[fi, 1] = float(row["lon"])

    size_gb = N_total * args.c_mac * 64 * 64 * 2 / 1e9
    print(f"Source zarr  : {zarr_path}  N={N_total}")
    print(f"Output zarr  : {args.out_zarr}")
    print(f"Expected size: ~{size_gb:.1f} GB (fp16, no compression)")
    print(f"Device       : {device}  batch_size={args.batch_size}  c_mac={args.c_mac}")

    encoder = MacroEncoder(c_mac=args.c_mac).to(device)
    state   = torch.load(args.encoder_ckpt, map_location=device)
    encoder.load_state_dict(state)
    encoder.eval()
    for p in encoder.parameters():
        p.requires_grad_(False)
    print("MacroEncoder loaded and frozen.\n")

    out = zarr.open(
        str(args.out_zarr),
        mode="w",
        shape=(N_total, args.c_mac, 64, 64),
        chunks=(1, args.c_mac, 64, 64),
        dtype=np.float16,
        compressor=None,
        zarr_format=2,
    )

    bs        = args.batch_size
    n_batches = (N_total + bs - 1) // bs

    with torch.no_grad():
        for b in tqdm(range(n_batches), desc="Encoding macro features"):
            s = b * bs
            e = min(s + bs, N_total)

            imgs_raw  = np.asarray(src[s:e, 0], dtype=np.float32)
            imgs_norm = (imgs_raw[:, None] - BT_MEAN) / BT_STD        # (B, 1, 256, 256)

            ll       = latlon_all[s:e]                                 # (B, 2)
            ll_norm  = (ll - META_MEAN[:2]) / META_STD[:2]

            imgs_t = torch.from_numpy(imgs_norm).to(device)
            ll_t   = torch.from_numpy(ll_norm).to(device)

            feats = encoder(imgs_t, ll_t)                              # (B, c_mac, 64, 64)
            out[s:e] = feats.cpu().to(torch.float16).numpy()

    actual_gb = sum(
        Path(f).stat().st_size for f in Path(str(args.out_zarr)).rglob("*") if Path(f).is_file()
    ) / 1e9
    print(f"\nDone. Actual disk usage: {actual_gb:.1f} GB")
    print(f"Output: {args.out_zarr}")


if __name__ == "__main__":
    main()
