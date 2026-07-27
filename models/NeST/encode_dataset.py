#!/usr/bin/env python3
"""
Offline encoding: 256×256 raw images → 64×64 latent features.

Uses the pre-trained MacroEncoder (mae_encoder_only.pt) to encode every frame
in images.zarr once, saving results to encoded.zarr (N, C_mac, 64, 64).

This is a one-time preprocessing step. The resulting zarr is consumed by
NeST-Lite (model_lite.py + dataset_lite.py), eliminating the encoder from
the training loop entirely.

Usage
-----
  python models/NeST/encode_dataset.py
  python models/NeST/encode_dataset.py \\
      --encoder-ckpt models/NeST/mae_encoder_only.pt \\
      --out-zarr data/processed/digital_typhoon/encoded.zarr \\
      --batch-size 256 --c-mac 32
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

from models.NeST.model import MacroEncoder
from models.NeST.dataset import BT_MEAN, BT_STD, LAT_MEAN, LAT_STD, LON_MEAN, LON_STD


def build_parser():
    p = argparse.ArgumentParser()
    p.add_argument("--benchmark-dir", type=Path,
                   default=PROJECT_ROOT / "data" / "benchmark" / "typhoon_prediction")
    p.add_argument("--encoder-ckpt", type=Path,
                   default=PROJECT_ROOT / "models" / "checkpoints" / "NeST" / "mae_encoder_only.pt")
    p.add_argument("--out-zarr", type=Path,
                   default=PROJECT_ROOT / "data" / "processed" / "digital_typhoon" / "encoded.zarr")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--c-mac", type=int, default=32)
    p.add_argument("--device", default="auto")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") \
             if args.device == "auto" else torch.device(args.device)

    # ── load metadata ────────────────────────────────────────────────────────
    cfg_path = args.benchmark_dir / "config.yaml"
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)
    processed_dir = Path(cfg["processed_dir"])
    zarr_path = processed_dir / "images.zarr"

    # Full metadata (all splits)
    meta_df = pd.read_parquet(processed_dir / "metadata.parquet")
    frame_idx_to_ll = meta_df.set_index("frame_idx")[["lat", "lon"]]

    # Open source zarr
    src = zarr.open(str(zarr_path), mode="r")
    N_total = src.shape[0]          # 198832
    C_mac   = args.c_mac            # 32
    H_enc   = 64
    W_enc   = 64

    print(f"Source zarr:  {zarr_path}  shape={src.shape}")
    print(f"Output zarr:  {args.out_zarr}")
    print(f"Encoder ckpt: {args.encoder_ckpt}")
    print(f"Device: {device}  batch_size={args.batch_size}")

    # ── load encoder ─────────────────────────────────────────────────────────
    encoder = MacroEncoder(c_mac=C_mac).to(device)
    state = torch.load(args.encoder_ckpt, map_location=device)
    encoder.load_state_dict(state)
    encoder.eval()
    for p in encoder.parameters():
        p.requires_grad_(False)
    print("Encoder loaded and frozen.")

    # ── create output zarr ────────────────────────────────────────────────────
    # chunk per-frame: (1, C, H_enc, W_enc) for random-access efficiency
    out = zarr.open(
        str(args.out_zarr),
        mode="w",
        shape=(N_total, C_mac, H_enc, W_enc),
        chunks=(1, C_mac, H_enc, W_enc),   # per-frame chunks like images.zarr
        dtype="float32",
        zarr_format=2,
    )

    # ── encode in batches ────────────────────────────────────────────────────
    # We iterate over ALL frame indices (0..N_total-1).
    # Frames not in metadata get lat=LAT_MEAN, lon=LON_MEAN (neutral FiLM).
    all_frame_indices = np.arange(N_total, dtype=np.int64)

    # Build lat/lon array for every frame index
    # Default: dataset mean (neutral FiLM output ≈ no shift)
    all_lat = np.full(N_total, LAT_MEAN, dtype=np.float32)
    all_lon = np.full(N_total, LON_MEAN, dtype=np.float32)
    known = frame_idx_to_ll.index.values
    # only fill indices within zarr range
    valid_mask = known < N_total
    known_valid = known[valid_mask]
    all_lat[known_valid] = frame_idx_to_ll.loc[known_valid, "lat"].values.astype(np.float32)
    all_lon[known_valid] = frame_idx_to_ll.loc[known_valid, "lon"].values.astype(np.float32)

    # Normalise lat/lon once
    lat_norm = (all_lat - LAT_MEAN) / LAT_STD
    lon_norm = (all_lon - LON_MEAN) / LON_STD

    bs = args.batch_size
    n_batches = (N_total + bs - 1) // bs

    with torch.no_grad():
        for b in tqdm(range(n_batches), desc="Encoding"):
            s = b * bs
            e = min(s + bs, N_total)

            # Load raw images: (batch, 1, 256, 256)
            imgs_raw = np.asarray(src[s:e, 0], dtype=np.float32)  # (batch, 256, 256)
            imgs_norm = (imgs_raw[:, None] - BT_MEAN) / BT_STD     # (batch, 1, 256, 256)

            lat_b = lat_norm[s:e]
            lon_b = lon_norm[s:e]
            latlon = np.stack([lat_b, lon_b], axis=1)              # (batch, 2)

            imgs_t  = torch.from_numpy(imgs_norm).to(device)
            ll_t    = torch.from_numpy(latlon).to(device)

            encoded = encoder(imgs_t, ll_t)                        # (batch, C, 64, 64)
            out[s:e] = encoded.cpu().numpy()

    print(f"\nDone. Encoded zarr written to: {args.out_zarr}")
    print(f"Shape: {out.shape}  dtype: {out.dtype}")


if __name__ == "__main__":
    main()