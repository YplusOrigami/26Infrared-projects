#!/usr/bin/env python3
"""
NeST inference demo — autoregressive prediction vs ground truth.

Picks one typhoon from the val set, runs the model autoregressively,
and saves a comparison figure with:
  - Row 1: input frames (last 3 of T_in=6)
  - Row 2: predicted images (T_pred=12, shown at uniform intervals)
  - Row 3: ground-truth images (same steps)
  - Row 4: |pred - gt| difference maps
  - Row 5: track comparison (lat/lon trajectory)

Usage
-----
  python models/NeST/inference_demo.py
  python models/NeST/inference_demo.py --typhoon-id 200514 --out figures/nest_demo.png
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

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from models.NeST.dataset import (
    TyphoonNeST, make_splits,
    BT_MEAN, BT_STD, LAT_MEAN, LAT_STD, LON_MEAN, LON_STD, META_MEAN, META_STD,
)
from models.NeST.model import NeST


# ── helpers ───────────────────────────────────────────────────────────────────

def denorm_img(t: torch.Tensor) -> np.ndarray:
    """(1,H,W) normalised → (H,W) in Kelvin, clipped to [200, 320]."""
    arr = (t.squeeze().cpu().float().numpy() * BT_STD + BT_MEAN)
    return np.clip(arr, 200, 320)


def denorm_ll(norm_lat: float, norm_lon: float):
    lat = norm_lat * LAT_STD + LAT_MEAN
    lon = norm_lon * LON_STD  + LON_MEAN
    return lat, lon


def pick_typhoon(meta_df: pd.DataFrame, val_ids: list[str],
                 typhoon_id: str | None, t_in: int, t_pred: int) -> str:
    need = t_in + t_pred
    if typhoon_id is not None:
        return typhoon_id
    # pick longest val typhoon
    best, best_len = None, 0
    for tid in val_ids:
        n = len(meta_df[meta_df["typhoon_id"] == tid])
        if n >= need and n > best_len:
            best, best_len = tid, n
    if best is None:
        raise RuntimeError("No val typhoon long enough for inference.")
    return best


# ── main ──────────────────────────────────────────────────────────────────────

def build_parser():
    p = argparse.ArgumentParser()
    p.add_argument("--benchmark-dir", type=Path,
                   default=PROJECT_ROOT / "data" / "benchmark" / "typhoon_prediction")
    p.add_argument("--ckpt", type=Path,
                   default=PROJECT_ROOT / "models" / "checkpoints" / "NeST" / "nest_joint_best.pt")
    p.add_argument("--out", type=Path,
                   default=PROJECT_ROOT / "figures" / "nest_inference_demo.png")
    p.add_argument("--typhoon-id", default=None)
    p.add_argument("--start-offset", type=int, default=0,
                   help="frame offset within the typhoon sequence")
    p.add_argument("--device", default="auto")
    # model arch (must match checkpoint)
    p.add_argument("--c-mac",   type=int, default=32)
    p.add_argument("--d-cross", type=int, default=64)
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--n-cross", type=int, default=4)
    p.add_argument("--t-in",    type=int, default=6)
    p.add_argument("--t-pred",  type=int, default=12)
    p.add_argument("--p-patch", type=int, default=3)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)

    # device
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    # data
    cfg_path = args.benchmark_dir / "config.yaml"
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)
    zarr_path = Path(cfg["processed_dir"]) / "images.zarr"
    meta_df   = pd.read_parquet(args.benchmark_dir / "train.parquet")

    _, val_ds = make_splits(meta_df, zarr_path, args.t_in, args.t_pred)
    val_ids = list({s.meta_in for s in []})  # just need val typhoon ids
    # recompute val_ids the same way make_splits does
    all_ids = sorted(meta_df["typhoon_id"].unique())
    import numpy as _np
    rng = _np.random.default_rng(42)
    rng.shuffle(all_ids)
    n_val = max(1, int(len(all_ids) * 0.15))
    val_ids = list(all_ids[:n_val])

    typhoon_id = pick_typhoon(meta_df, val_ids, args.typhoon_id,
                              args.t_in, args.t_pred)
    print(f"Typhoon: {typhoon_id}")

    # build single-typhoon dataset to get a sample
    import zarr as _zarr
    zstore = _zarr.open(str(zarr_path))
    tid_df = meta_df[meta_df["typhoon_id"] == typhoon_id].reset_index(drop=True)
    offset = args.start_offset
    need   = args.t_in + args.t_pred
    if len(tid_df) < offset + need:
        raise RuntimeError(f"Typhoon {typhoon_id} too short for offset={offset}")

    rows = tid_df.iloc[offset : offset + need]

    def load_frame(frame_idx):
        return np.asarray(zstore[frame_idx, 0], dtype=np.float32)

    imgs_all = np.stack([load_frame(r.frame_idx) for _, r in rows.iterrows()])  # (T_in+T_pred, H, W)
    meta_all = rows[["lat","lon","pressure","wind"]].values.astype(np.float32)  # (T_in+T_pred, 4)

    T_in, T_pred = args.t_in, args.t_pred

    # normalise
    imgs_norm = (imgs_all - BT_MEAN) / BT_STD          # (T, H, W)
    meta_norm = (meta_all - META_MEAN) / META_STD       # (T, 4)

    imgs_in_t  = torch.from_numpy(imgs_norm[:T_in, None]).unsqueeze(0).to(device)   # (1,T_in,1,H,W)
    meta_in_t  = torch.from_numpy(meta_norm[:T_in]).unsqueeze(0).to(device)          # (1,T_in,4)
    imgs_tgt   = imgs_norm[T_in:]   # (T_pred, H, W)  ground truth, numpy
    meta_tgt   = meta_all[T_in:]    # (T_pred, 4)  unnormalised

    # model
    model = NeST(
        c_mac   = args.c_mac,
        d       = args.d_cross,
        n_heads = args.n_heads,
        n_cross = args.n_cross,
        p_patch = args.p_patch,
        t_in    = args.t_in,
        t_pred  = args.t_pred,
    ).to(device)

    state = torch.load(args.ckpt, map_location=device)
    model.load_state_dict(state)
    model.eval()
    print(f"Loaded checkpoint: {args.ckpt}")

    with torch.no_grad():
        out = model(imgs_in_t, meta_in_t, macro_gt=None, ss_prob=0.0)

    pred_imgs = out["pred_images"].squeeze(0).cpu()   # (T_pred, 1, H, W)
    pred_ll   = out["pred_latlon"].squeeze(0).cpu()   # (T_pred, 2)  normalised

    # denormalise predictions
    pred_imgs_k = np.stack([denorm_img(pred_imgs[t]) for t in range(T_pred)])   # (T_pred,H,W)
    gt_imgs_k   = imgs_all[T_in:]                                                # (T_pred,H,W)

    pred_lats = pred_ll[:, 0].numpy() * LAT_STD + LAT_MEAN
    pred_lons = pred_ll[:, 1].numpy() * LON_STD + LON_MEAN
    gt_lats   = meta_tgt[:, 0]
    gt_lons   = meta_tgt[:, 1]
    in_lats   = meta_all[:T_in, 0]
    in_lons   = meta_all[:T_in, 1]

    # ── figure ────────────────────────────────────────────────────────────────
    # Choose 6 evenly-spaced steps to display
    show_steps = np.linspace(0, T_pred - 1, 6, dtype=int)

    fig = plt.figure(figsize=(20, 16))
    fig.suptitle(f"NeST Inference — Typhoon {typhoon_id}  (offset={offset})",
                 fontsize=14, fontweight="bold", y=0.98)

    gs = gridspec.GridSpec(5, 6, figure=fig,
                           hspace=0.35, wspace=0.08,
                           left=0.05, right=0.97, top=0.93, bottom=0.08)

    vmin, vmax = 200, 310
    cmap = "RdBu_r"
    diff_cmap = "hot_r"

    row_labels = ["Predicted", "Ground Truth", "|Pred − GT|"]

    for col_i, t in enumerate(show_steps):
        pred_k = pred_imgs_k[t]
        gt_k   = gt_imgs_k[t]
        diff_k = np.abs(pred_k - gt_k)

        for row_i, (arr, cm, vn, vx) in enumerate([
            (pred_k, cmap,      vmin, vmax),
            (gt_k,   cmap,      vmin, vmax),
            (diff_k, diff_cmap, 0,    30),
        ]):
            ax = fig.add_subplot(gs[row_i, col_i])
            im = ax.imshow(arr, cmap=cm, vmin=vn, vmax=vx, origin="upper")
            ax.set_xticks([]); ax.set_yticks([])
            if col_i == 0:
                ax.set_ylabel(row_labels[row_i], fontsize=9)
            ax.set_title(f"t+{t+1}h", fontsize=8)
            if col_i == 5:
                plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # ── row 4: input frames (last 3) ─────────────────────────────────────────
    in_show = [3, 4, 5]
    for col_i, t in enumerate(in_show):
        ax = fig.add_subplot(gs[3, col_i])
        arr = np.clip(imgs_all[t] * 1.0, 200, 320)
        im  = ax.imshow(arr, cmap=cmap, vmin=vmin, vmax=vmax, origin="upper")
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"Input t−{5-t}h", fontsize=8)
        if col_i == 0:
            ax.set_ylabel("Input", fontsize=9)
    for col_i in range(3, 6):
        fig.add_subplot(gs[3, col_i]).axis("off")

    # ── row 5: track ─────────────────────────────────────────────────────────
    ax_track = fig.add_subplot(gs[4, :])

    ax_track.plot(in_lons, in_lats, "k--o", ms=4, lw=1.2,
                  label="Input track", zorder=3)
    ax_track.plot(gt_lons, gt_lats, "b-o", ms=5, lw=1.5,
                  label="Ground truth", zorder=4)
    ax_track.plot(pred_lons, pred_lats, "r-^", ms=5, lw=1.5,
                  label="Predicted", zorder=5)

    # mark start of prediction
    ax_track.axvline(in_lons[-1], color="gray", lw=0.8, ls=":")

    # annotate step numbers
    for t in show_steps:
        ax_track.annotate(f"t+{t+1}", (pred_lons[t], pred_lats[t]),
                          textcoords="offset points", xytext=(4, 4),
                          fontsize=6, color="red")
        ax_track.annotate(f"t+{t+1}", (gt_lons[t], gt_lats[t]),
                          textcoords="offset points", xytext=(4, -8),
                          fontsize=6, color="blue")

    # per-step errors
    lat_errs = np.abs(pred_lats - gt_lats)
    lon_errs = np.abs(pred_lons - gt_lons)
    dist_km  = np.sqrt((lat_errs * 111)**2 + (lon_errs * 111 * np.cos(np.radians(gt_lats)))**2)

    ax_track.set_xlabel("Longitude (°E)", fontsize=9)
    ax_track.set_ylabel("Latitude (°N)", fontsize=9)
    ax_track.legend(fontsize=9, loc="upper left")
    ax_track.grid(True, alpha=0.3)
    ax_track.set_title(
        f"Track prediction  |  mean Δlat={lat_errs.mean():.2f}°  "
        f"Δlon={lon_errs.mean():.2f}°  dist={dist_km.mean():.1f} km",
        fontsize=10
    )

    # inset: error-over-time
    ax_err = ax_track.inset_axes([0.75, 0.05, 0.23, 0.45])
    steps  = np.arange(1, T_pred + 1)
    ax_err.plot(steps, dist_km, "k-o", ms=3, lw=1.2)
    ax_err.set_xlabel("Step", fontsize=7)
    ax_err.set_ylabel("Dist err (km)", fontsize=7)
    ax_err.tick_params(labelsize=6)
    ax_err.grid(True, alpha=0.3)
    ax_err.set_title("Track error", fontsize=7)

    # print table
    print("\nStep  Δlat(°)  Δlon(°)  dist(km)")
    print("────  ───────  ───────  ────────")
    for t in range(T_pred):
        print(f"  {t+1:2d}    {lat_errs[t]:.3f}    {lon_errs[t]:.3f}    {dist_km[t]:.1f}")
    print(f"\nMean  {lat_errs.mean():.3f}    {lon_errs.mean():.3f}    {dist_km.mean():.1f}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved: {args.out}")


if __name__ == "__main__":
    main()