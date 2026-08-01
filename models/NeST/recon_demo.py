#!/usr/bin/env python3
"""
NeST-Lite reconstruction comparison.

Pipeline:
  GT latent (64x64) ──────────────────────────────┐
                                                   ├─ MacroDecoder → 256x256 image
  Pred latent (64x64, from NeST-Lite) ────────────┘

Saves a figure: 3 rows (GT image / Reconstructed from pred latent / difference),
6 time steps.

Usage
-----
  python models/NeST/recon_demo.py
  python models/NeST/recon_demo.py --typhoon-id 199815
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
import zarr

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from models.NeST.model      import MacroAE, MacroDecoder
from models.NeST.model_lite import NeSTLite
from models.NeST.dataset    import BT_MEAN, BT_STD, META_MEAN, META_STD


def build_parser():
    p = argparse.ArgumentParser()
    p.add_argument("--benchmark-dir", type=Path,
                   default=PROJECT_ROOT / "data" / "benchmark" / "typhoon_prediction")
    p.add_argument("--encoded-zarr", type=Path,
                   default=PROJECT_ROOT / "data" / "processed" / "digital_typhoon" / "encoded.zarr")
    p.add_argument("--images-zarr",  type=Path, default=None,
                   help="raw images zarr (auto-detected from config if not set)")
    p.add_argument("--ckpt", type=Path,
                   default=PROJECT_ROOT / "models" / "checkpoints" / "NeST" / "nest_lite_best.pt")
    p.add_argument("--mae-ckpt", type=Path,
                   default=PROJECT_ROOT / "models" / "checkpoints" / "NeST" / "mae_best.pt")
    p.add_argument("--encoder2-ckpt", type=Path,
                   default=PROJECT_ROOT / "models" / "checkpoints" / "NeST" / "macro_enc2_only.pt")
    p.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "figures")
    p.add_argument("--typhoon-id", default=None)
    p.add_argument("--start-offset", type=int, default=0)
    p.add_argument("--device", default="auto")
    p.add_argument("--c-in",    type=int, default=32)
    p.add_argument("--c-mac2",  type=int, default=32)
    p.add_argument("--c-mac",   type=int, default=32)
    p.add_argument("--d",       type=int, default=64)
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--n-cross", type=int, default=4)
    p.add_argument("--t-in",    type=int, default=6)
    p.add_argument("--t-pred",  type=int, default=12)
    p.add_argument("--p-patch", type=int, default=3)
    return p


def decode_latents(decoder: MacroDecoder, latents: np.ndarray,
                   latlon: np.ndarray, device: torch.device) -> np.ndarray:
    """latents (T,C,64,64), latlon (T,2) → images (T,256,256) in BT-K scale"""
    T = latents.shape[0]
    z  = torch.from_numpy(latents).to(device)
    ll = torch.from_numpy(latlon).to(device)
    with torch.no_grad():
        imgs = decoder(z, ll).squeeze(1).cpu().numpy()   # (T, 256, 256)
    return np.clip(imgs * BT_STD + BT_MEAN, 200, 320)


def main(argv=None):
    args   = build_parser().parse_args(argv)
    device = (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")) \
             if args.device == "auto" else torch.device(args.device)

    cfg = yaml.safe_load(open(args.benchmark_dir / "config.yaml"))
    processed_dir = Path(cfg["processed_dir"])
    images_zarr_path = args.images_zarr or processed_dir / "images.zarr"

    meta_df  = pd.read_parquet(args.benchmark_dir / "train.parquet")
    enc_zarr = zarr.open(str(args.encoded_zarr), mode="r")
    img_zarr = zarr.open(str(images_zarr_path),  mode="r")

    # val split (same seed as training)
    all_ids = sorted(meta_df["typhoon_id"].unique())
    rng = np.random.default_rng(42)
    rng.shuffle(all_ids)
    val_ids = list(all_ids[:max(1, int(len(all_ids) * 0.15))])

    need = args.t_in + args.t_pred
    if args.typhoon_id is not None:
        typhoon_id = args.typhoon_id
    else:
        best, best_len = None, 0
        for tid in val_ids:
            n = len(meta_df[meta_df["typhoon_id"] == tid])
            if n >= need and n > best_len:
                best, best_len = tid, n
        typhoon_id = best
    print(f"Typhoon: {typhoon_id}")

    tid_df = meta_df[meta_df["typhoon_id"] == typhoon_id].sort_values("frame_idx").reset_index(drop=True)
    rows   = tid_df.iloc[args.start_offset : args.start_offset + need]
    fidx   = rows["frame_idx"].tolist()
    meta   = rows[["lat", "lon", "pressure", "wind"]].values.astype(np.float32)

    # raw images (T, 256, 256)
    imgs_raw = np.stack([np.asarray(img_zarr[fi, 0], dtype=np.float32) for fi in fidx])
    imgs_bt  = np.clip(imgs_raw, 200, 320)

    # encoded latents (T, 32, 64, 64)
    feats_all = np.stack([np.asarray(enc_zarr[fi], dtype=np.float32) for fi in fidx])

    # normalised lat/lon for decoder FiLM conditioning
    latlon_norm = (meta[:, :2] - META_MEAN[:2]) / META_STD[:2]

    T_in, T_pred = args.t_in, args.t_pred
    feats_in_t = torch.from_numpy(feats_all[:T_in]).unsqueeze(0).to(device)

    # ── load NeST-Lite ──────────────────────────────────────────────────────────
    model = NeSTLite(c_in=args.c_in, c_mac2=args.c_mac2, d=args.d,
                     n_heads=args.n_heads, n_cross=args.n_cross,
                     p_patch=args.p_patch, t_in=T_in, t_pred=T_pred).to(device)
    model.load_state_dict(torch.load(args.ckpt, map_location=device))
    enc2_state = torch.load(args.encoder2_ckpt, map_location=device)
    model.core.macro_enc2.load_state_dict(enc2_state)
    model.eval()
    print(f"NeST-Lite loaded: {args.ckpt}")

    # ── load MacroDecoder ───────────────────────────────────────────────────────
    mae = MacroAE(c_mac=args.c_mac).to(device)
    mae.load_state_dict(torch.load(args.mae_ckpt, map_location=device))
    decoder = mae.mac_decoder
    decoder.eval()
    print(f"MacroDecoder loaded: {args.mae_ckpt}")

    # ── inference ───────────────────────────────────────────────────────────────
    with torch.no_grad():
        out = model(feats_in_t, macro_gt=None, ss_prob=0.0)
    pred_lats = out["pred_latents"].squeeze(0).cpu().numpy()   # (T_pred, 32, 64, 64)
    gt_lats   = feats_all[T_in:]                               # (T_pred, 32, 64, 64)

    ll_tgt = latlon_norm[T_in:]   # (T_pred, 2)

    gt_imgs_256   = decode_latents(decoder, gt_lats,   ll_tgt, device)   # (T_pred,256,256)
    pred_imgs_256 = decode_latents(decoder, pred_lats, ll_tgt, device)

    gt_raw_256 = imgs_bt[T_in:]   # original raw images, no decode needed

    # ── figure: 4 rows × 6 steps ────────────────────────────────────────────────
    show_steps = np.linspace(0, T_pred - 1, 6, dtype=int)
    cmap = "RdBu_r"
    vmin, vmax = 200, 320

    fig, axes = plt.subplots(4, 6, figsize=(20, 13))
    fig.suptitle(f"NeST-Lite Reconstruction Comparison — Typhoon {typhoon_id}",
                 fontsize=13, fontweight="bold")

    row_labels = [
        "GT (raw image)",
        "GT decoded (latent -> 256x256)",
        "Pred decoded (latent -> 256x256)",
        "|GT decoded - Pred decoded|",
    ]

    for col_i, t in enumerate(show_steps):
        diff = np.abs(gt_imgs_256[t] - pred_imgs_256[t])
        arrs = [gt_raw_256[t], gt_imgs_256[t], pred_imgs_256[t], diff]
        cmaps_row = [cmap, cmap, cmap, "hot"]
        vns = [vmin, vmin, vmin, 0]
        vxs = [vmax, vmax, vmax, diff.max() + 1e-3]

        for row_i in range(4):
            ax = axes[row_i, col_i]
            im = ax.imshow(arrs[row_i], cmap=cmaps_row[row_i],
                           vmin=vns[row_i], vmax=vxs[row_i], origin="upper")
            ax.set_xticks([]); ax.set_yticks([])
            if col_i == 0:
                ax.set_ylabel(row_labels[row_i], fontsize=8)
            if row_i == 0:
                ax.set_title(f"t+{t+1}h", fontsize=9)
            if col_i == 5:
                fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.tight_layout(rect=[0, 0, 1, 0.97])
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out_dir / f"nest_lite_recon_{typhoon_id}.png"
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved: {out_path}")

    # per-step RMSE in pixel space (K)
    print(f"\nStep  RMSE (K, 256x256)")
    print("────  ──────────────────")
    for t in range(T_pred):
        rmse = float(np.sqrt(np.mean((pred_imgs_256[t] - gt_imgs_256[t])**2)))
        print(f"  {t+1:2d}   {rmse:.3f}")
    overall = float(np.sqrt(np.mean((pred_imgs_256 - gt_imgs_256)**2)))
    print(f"Mean   {overall:.3f}")


if __name__ == "__main__":
    main()
