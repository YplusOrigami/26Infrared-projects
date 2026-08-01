#!/usr/bin/env python3
"""
Offline encoding: 256x256 raw images -> (d, 256, 256) node features.

存储格式：zarr + blosc-lz4 压缩，chunk=1帧。
压缩率约 3-5x，实际占用约 30-50 GB（未压缩 fp16 为 155 GB）。
chunk=1 保证随机访问时只解压单帧，训练 IO 开销极小。

Usage
-----
  python models/NeST/encode_node_features.py
  python models/NeST/encode_node_features.py \\
      --node-encoder-ckpt models/checkpoints/NeST/node_encoder_only.pt \\
      --batch-size 64 --d 64
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numcodecs
import numpy as np
import torch
import zarr
import yaml
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from models.NeST.model   import NodeEncoder
from models.NeST.dataset import BT_MEAN, BT_STD


def build_parser():
    p = argparse.ArgumentParser()
    p.add_argument("--benchmark-dir", type=Path,
                   default=PROJECT_ROOT / "data" / "benchmark" / "typhoon_prediction")
    p.add_argument("--node-encoder-ckpt", type=Path,
                   default=PROJECT_ROOT / "models" / "checkpoints" / "NeST" / "node_encoder_only.pt")
    p.add_argument("--out-zarr", type=Path,
                   default=PROJECT_ROOT / "data" / "processed" / "digital_typhoon" / "node_features.zarr",
                   help="输出 zarr（blosc-lz4 压缩，chunk=1帧）")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--d",          type=int, default=64,
                   help="NodeEncoder output channels (must match --d in train.py)")
    p.add_argument("--device", default="auto")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") \
             if args.device == "auto" else torch.device(args.device)

    # ── config & source zarr ──────────────────────────────────────────────────
    cfg_path = args.benchmark_dir / "config.yaml"
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)
    zarr_path = Path(cfg["processed_dir"]) / "images.zarr"

    src     = zarr.open(str(zarr_path), mode="r")
    N_total = src.shape[0]

    size_raw = N_total * args.d * 256 * 256 * 2 / 1e9
    print(f"Source zarr  : {zarr_path}  N={N_total}")
    print(f"Output zarr  : {args.out_zarr}")
    print(f"Expected size: ~{size_raw:.0f} GB data + ~{N_total/1e6*4:.0f} GB metadata (fp16, no compression)")
    print(f"Device       : {device}  batch_size={args.batch_size}  d={args.d}")

    # ── load NodeEncoder ──────────────────────────────────────────────────────
    encoder = NodeEncoder(d=args.d).to(device)
    state   = torch.load(args.node_encoder_ckpt, map_location=device)
    encoder.load_state_dict(state)
    encoder.eval()
    for p in encoder.parameters():
        p.requires_grad_(False)
    print("NodeEncoder loaded and frozen.\n")

    # ── create output zarr（blosc-lz4，chunk=1帧）────────────────────────────
    compressor = numcodecs.Blosc(cname="lz4", clevel=5,
                                 shuffle=numcodecs.Blosc.BITSHUFFLE)
    out = zarr.open(
        str(args.out_zarr),
        mode="w",
        shape=(N_total, args.d, 256, 256),
        chunks=(1, args.d, 256, 256),
        dtype=np.float16,
        compressor=None,
        zarr_format=2,
    )

    # ── encode in batches ─────────────────────────────────────────────────────
    bs        = args.batch_size
    n_batches = (N_total + bs - 1) // bs

    with torch.no_grad():
        for b in tqdm(range(n_batches), desc="Encoding node features"):
            s = b * bs
            e = min(s + bs, N_total)

            imgs_raw  = np.asarray(src[s:e, 0], dtype=np.float32)   # (B, 256, 256)
            imgs_norm = (imgs_raw[:, None] - BT_MEAN) / BT_STD       # (B, 1, 256, 256)
            imgs_t    = torch.from_numpy(imgs_norm).to(device)

            feats = encoder(imgs_t)                                   # (B, d, 256, 256)
            out[s:e] = feats.cpu().to(torch.float16).numpy()

    actual_gb = sum(
        Path(f).stat().st_size for f in Path(str(args.out_zarr)).rglob("*") if Path(f).is_file()
    ) / 1e9
    print(f"\nDone. Actual disk usage: {actual_gb:.1f} GB")
    print(f"Output: {args.out_zarr}")


if __name__ == "__main__":
    main()
