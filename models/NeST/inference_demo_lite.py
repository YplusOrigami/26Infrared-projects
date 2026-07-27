#!/usr/bin/env python3
"""
NeST-Lite inference demo.

Picks one typhoon from the val set, runs the model autoregressively,
decodes predicted latents back to 256x256 images via the frozen MacroDecoder,
and saves a comparison figure.

Usage
-----
  python models/NeST/inference_demo_lite.py
  python models/NeST/inference_demo_lite.py --typhoon-id 200514
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
import torch
import yaml
import zarr as _zarr

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from models.NeST.dataset import BT_MEAN, BT_STD, LAT_MEAN, LAT_STD, LON_MEAN, LON_STD, META_MEAN, META_STD
from models.NeST.model import MacroAE as MacroAE1
from models.NeST.model_lite import NeSTLite
from models.NeST.dataset_lite import make_splits_lite


def build_parser():
    p = argparse.ArgumentParser()
    p.add_argument("--benchmark-dir", type=Path,
                   default=PROJECT_ROOT / "data" / "benchmark" / "typhoon_prediction")
    p.add_argument("--encoded-zarr", type=Path,
                   default=PROJECT_ROOT / "data" / "processed" / "digital_typhoon" / "encoded.zarr")
    p.add_argument("--ckpt", type=Path,
                   default=PROJECT_ROOT / "models" / "checkpoints" / "NeST" / "nest_lite_best.pt")
    p.add_argument("--mae-ckpt", type=Path,
                   default=PROJECT_ROOT / "models" / "checkpoints" / "NeST" / "mae_best.pt",
                   help="MacroAE checkpoint for decoding latents -> 256x256 images")
    p.add_argument("--encoder2-ckpt", type=Path,
                   default=PROJECT_ROOT / "models" / "checkpoints" / "NeST" / "macro_enc2_only.pt")
    p.add_argument("--out", type=Path,
                   default=PROJECT_ROOT / "figures" / "nest_lite_inference_demo.png")
    p.add_argument("--typhoon-id", default=None)
    p.add_argument("--start-offset", type=int, default=0)
    p.add_argument("--device", default="auto")
    p.add_argument("--c-in",    type=int, default=32)
    p.add_argument("--c-mac2",  type=int, default=32)
    p.add_argument("--c-mac",   type=int, default=32)
    p.add_argument("--d",       type=int, default=128)
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--n-cross", type=int, default=4)
    p.add_argument("--t-in",    type=int, default=6)
    p.add_argument("--t-pred",  type=int, default=12)
    p.add_argument("--p-patch", type=int, default=3)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    device = (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")) \
             if args.device == "auto" else torch.device(args.device)

    # ── data ──────────────────────────────────────────────────────────────────
    cfg = yaml.safe_load(open(args.benchmark_dir / "config.yaml"))
    processed_dir = Path(cfg["processed_dir"])
    meta_df  = pd.read_parquet(args.benchmark_dir / "train.parquet")
    images_zarr = _zarr.open(str(processed_dir / "images.zarr"), mode="r")
    enc_zarr    = _zarr.open(str(args.encoded_zarr), mode="r")

    # same split as training
    all_ids = sorted(meta_df["typhoon_id"].unique())
    rng = np.random.default_rng(42)
    rng.shuffle(all_ids)
    n_val   = max(1, int(len(all_ids) * 0.15))
    val_ids = list(all_ids[:n_val])

    # pick typhoon
    if args.typhoon_id is not None:
        typhoon_id = args.typhoon_id
    else:
        need = args.t_in + args.t_pred
        best, best_len = None, 0
        for tid in val_ids:
            n = len(meta_df[meta_df["typhoon_id"] == tid])
            if n >= need and n > best_len:
                best, best_len = tid, n
        typhoon_id = best
    print(f"Typhoon: {typhoon_id}")

    tid_df = meta_df[meta_df["typhoon_id"] == typhoon_id].sort_values("frame_idx").reset_index(drop=True)
    offset = args.start_offset
    need   = args.t_in + args.t_pred
    rows   = tid_df.iloc[offset : offset + need]

    frame_indices = rows["frame_idx"].tolist()
    meta_all = rows[["lat", "lon", "pressure", "wind"]].values.astype(np.float32)

    # raw images for display
    imgs_raw = np.stack([np.asarray(images_zarr[fi, 0], dtype=np.float32)
                         for fi in frame_indices])   # (T, 256, 256)

    # encoded latents for model input
    feats_all = np.stack([np.asarray(enc_zarr[fi], dtype=np.float32)
                          for fi in frame_indices])  # (T, C, 64, 64)

    T_in, T_pred = args.t_in, args.t_pred
    feats_in_t = torch.from_numpy(feats_all[:T_in]).unsqueeze(0).to(device)  # (1, T_in, C, 64, 64)

    # ── models ────────────────────────────────────────────────────────────────
    model = NeSTLite(c_in=args.c_in, c_mac2=args.c_mac2, d=args.d,
                     n_heads=args.n_heads, n_cross=args.n_cross,
                     p_patch=args.p_patch, t_in=T_in, t_pred=T_pred).to(device)
    model.load_state_dict(torch.load(args.ckpt, map_location=device))

    enc2_state = torch.load(args.encoder2_ckpt, map_location=device)
    model.core.macro_enc2.load_state_dict(enc2_state)
    for p in model.core.macro_enc2.parameters():
        p.requires_grad_(False)
    model.eval()
    print(f"Loaded NeST-Lite: {args.ckpt}")

    # MacroDecoder for latent -> 256x256
    mae1 = MacroAE1(c_mac=args.c_mac).to(device)
    mae1.load_state_dict(torch.load(args.mae_ckpt, map_location=device))
    dec1 = mae1.mac_decoder
    dec1.eval()
    print(f"Loaded MacroDecoder: {args.mae_ckpt}")

    # ── inference ─────────────────────────────────────────────────────────────
    with torch.no_grad():
        out = model(feats_in_t, macro_gt=None, ss_prob=0.0)

    pred_lats_t = out["pred_latents"].squeeze(0)   # (T_pred, C, 64, 64)
    pred_ll     = out["pred_latlon"].squeeze(0).cpu().numpy()   # (T_pred, 2) normalised

    with torch.no_grad():
        # decode predicted latents -> 256x256
        latlon_dummy  = torch.zeros(T_pred, 2, device=device)
        pred_imgs_256 = dec1(pred_lats_t, latlon_dummy).squeeze(1).cpu().numpy()
        # decode GT latents -> 256x256
        gt_feats_t    = torch.from_numpy(feats_all[T_in:]).to(device)
        gt_imgs_256   = dec1(gt_feats_t, latlon_dummy).squeeze(1).cpu().numpy()
    pred_imgs_k   = np.clip(pred_imgs_256 * BT_STD + BT_MEAN, 200, 320)
    gt_imgs_k     = np.clip(gt_imgs_256   * BT_STD + BT_MEAN, 200, 320)
    gt_imgs_raw_k = np.clip(imgs_raw[T_in:], 200, 320)

    # latent 可视化：取所有通道均值 (T_pred, 64, 64)
    pred_lat_vis = pred_lats_t.detach().cpu().numpy().mean(axis=1)   # (T_pred, 64, 64)
    gt_lat_vis   = feats_all[T_in:].mean(axis=1)                     # (T_pred, 64, 64)

    pred_lats_geo = pred_ll[:, 0] * LAT_STD + LAT_MEAN
    pred_lons_geo = pred_ll[:, 1] * LON_STD + LON_MEAN
    gt_lats   = meta_all[T_in:, 0]
    gt_lons   = meta_all[T_in:, 1]
    in_lats   = meta_all[:T_in, 0]
    in_lons   = meta_all[:T_in, 1]

    lat_errs = np.abs(pred_lats_geo - gt_lats)
    lon_errs = np.abs(pred_lons_geo - gt_lons)
    dist_km  = np.sqrt((lat_errs * 111)**2 +
                       (lon_errs * 111 * np.cos(np.radians(gt_lats)))**2)

    # ── figure ────────────────────────────────────────────────────────────────
    show_steps = np.linspace(0, T_pred - 1, 6, dtype=int)
    vmin, vmax = 200, 310
    cmap = "RdBu_r"

    fig = plt.figure(figsize=(22, 8))
    fig.suptitle(f"NeST-Lite Inference — Typhoon {typhoon_id}  (offset={offset})",
                 fontsize=14, fontweight="bold", y=1.01)

    gs = gridspec.GridSpec(3, 6, figure=fig,
                           hspace=0.35, wspace=0.08,
                           left=0.05, right=0.97, top=0.93, bottom=0.08)

    row_labels = ["Ground Truth", "Predicted"]

    for col_i, t in enumerate(show_steps):
        for row_i, (arr, cm, vn, vx) in enumerate([
            (gt_imgs_raw_k[t],  cmap, vmin, vmax),
            (pred_imgs_k[t],    cmap, vmin, vmax),
        ]):
            ax = fig.add_subplot(gs[row_i, col_i])
            im = ax.imshow(arr, cmap=cm, vmin=vn, vmax=vx, origin="upper")
            ax.set_xticks([]); ax.set_yticks([])
            if col_i == 0:
                ax.set_ylabel(row_labels[row_i], fontsize=9)
            if row_i == 0:
                ax.set_title(f"t+{t+1}h", fontsize=8)
            if col_i == 5:
                plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # row 2: track
    ax_track = fig.add_subplot(gs[2, :])
    ax_track.plot(in_lons,        in_lats,        "k--o", ms=4, lw=1.2, label="Input")
    ax_track.plot(gt_lons,        gt_lats,        "b-o",  ms=5, lw=1.5, label="GT")
    ax_track.plot(pred_lons_geo,  pred_lats_geo,  "r-^",  ms=5, lw=1.5, label="Predicted")
    ax_track.axvline(in_lons[-1], color="gray", lw=0.8, ls=":")
    for t in show_steps:
        ax_track.annotate(f"+{t+1}h", (pred_lons_geo[t], pred_lats_geo[t]),
                          textcoords="offset points", xytext=(4,  4), fontsize=6, color="red")
        ax_track.annotate(f"+{t+1}h", (gt_lons[t], gt_lats[t]),
                          textcoords="offset points", xytext=(4, -8), fontsize=6, color="blue")
    ax_track.set_xlabel("Longitude (E)", fontsize=9)
    ax_track.set_ylabel("Latitude (N)",  fontsize=9)
    ax_track.legend(fontsize=9, loc="upper left")
    ax_track.grid(True, alpha=0.3)
    ax_track.set_title(
        f"Track  |  mean Dlat={lat_errs.mean():.2f}  Dlon={lon_errs.mean():.2f}  dist={dist_km.mean():.1f} km",
        fontsize=10)

    ax_err = ax_track.inset_axes([0.75, 0.05, 0.23, 0.45])
    ax_err.plot(np.arange(1, T_pred+1), dist_km, "k-o", ms=3, lw=1.2)
    ax_err.set_xlabel("Step", fontsize=7); ax_err.set_ylabel("km", fontsize=7)
    ax_err.tick_params(labelsize=6); ax_err.grid(True, alpha=0.3)
    ax_err.set_title("Track error", fontsize=7)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved: {args.out}")

    # ── latent 空间对比图 ──────────────────────────────────────────────────────
    lat_out = args.out.with_name(args.out.stem + "_latent.png")
    vmin_l = min(pred_lat_vis.min(), gt_lat_vis.min())
    vmax_l = max(pred_lat_vis.max(), gt_lat_vis.max())

    fig2, axes = plt.subplots(3, 6, figsize=(22, 10))
    fig2.suptitle(f"NeST-Lite Latent Space — Typhoon {typhoon_id}  (64x64, channel mean)",
                  fontsize=13, fontweight="bold")
    row_labels2 = ["GT latent (encoded)", "Pred latent", "|GT - Pred|"]

    for col_i, t in enumerate(show_steps):
        err = np.abs(gt_lat_vis[t] - pred_lat_vis[t])
        for row_i, (arr, cm, vn, vx) in enumerate([
            (gt_lat_vis[t],   "RdYlBu_r", vmin_l, vmax_l),
            (pred_lat_vis[t], "RdYlBu_r", vmin_l, vmax_l),
            (err,             "hot",      0,      err.max() + 1e-6),
        ]):
            ax = axes[row_i, col_i]
            im = ax.imshow(arr, cmap=cm, vmin=vn, vmax=vx, origin="upper")
            ax.set_xticks([]); ax.set_yticks([])
            if col_i == 0:
                ax.set_ylabel(row_labels2[row_i], fontsize=9)
            if row_i == 0:
                ax.set_title(f"t+{t+1}h", fontsize=8)
            if col_i == 5:
                fig2.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig2.tight_layout()
    fig2.savefig(lat_out, dpi=140, bbox_inches="tight")
    plt.close(fig2)
    print(f"Saved: {lat_out}")

    print("\nStep  Dlat   Dlon   dist(km)")
    print("────  ─────  ─────  ────────")
    for t in range(T_pred):
        print(f"  {t+1:2d}   {lat_errs[t]:.3f}  {lon_errs[t]:.3f}  {dist_km[t]:.1f}")
    print(f"\nMean  {lat_errs.mean():.3f}  {lon_errs.mean():.3f}  {dist_km.mean():.1f}")


if __name__ == "__main__":
    main()
