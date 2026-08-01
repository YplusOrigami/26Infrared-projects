#!/usr/bin/env python3
"""
NeST-Lite 64×64 latent inference demo.

Picks one typhoon from the val set, runs the model, and compares
GT vs predicted 64×64 latents channel-by-channel.

Usage
-----
  python models/NeST/inference_latent_demo.py
  python models/NeST/inference_latent_demo.py --typhoon-id 200514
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

from models.NeST.model_lite import NeSTLite


def build_parser():
    p = argparse.ArgumentParser()
    p.add_argument("--benchmark-dir", type=Path,
                   default=PROJECT_ROOT / "data" / "benchmark" / "typhoon_prediction")
    p.add_argument("--encoded-zarr", type=Path,
                   default=PROJECT_ROOT / "data" / "processed" / "digital_typhoon" / "encoded.zarr")
    p.add_argument("--ckpt", type=Path,
                   default=PROJECT_ROOT / "models" / "checkpoints" / "NeST" / "nest_lite_best.pt")
    p.add_argument("--encoder2-ckpt", type=Path,
                   default=PROJECT_ROOT / "models" / "checkpoints" / "NeST" / "macro_enc2_only.pt")
    p.add_argument("--out-dir", type=Path,
                   default=PROJECT_ROOT / "figures")
    p.add_argument("--typhoon-id", default=None)
    p.add_argument("--start-offset", type=int, default=0)
    p.add_argument("--device", default="auto")
    # must match training config
    p.add_argument("--c-in",    type=int, default=32)
    p.add_argument("--c-mac2",  type=int, default=32)
    p.add_argument("--d",       type=int, default=64)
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

    cfg = yaml.safe_load(open(args.benchmark_dir / "config.yaml"))
    meta_df = pd.read_parquet(args.benchmark_dir / "train.parquet")
    enc_zarr = zarr.open(str(args.encoded_zarr), mode="r")

    # same val split as training
    all_ids = sorted(meta_df["typhoon_id"].unique())
    rng = np.random.default_rng(42)
    rng.shuffle(all_ids)
    n_val   = max(1, int(len(all_ids) * 0.15))
    val_ids = list(all_ids[:n_val])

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
    frame_indices = rows["frame_idx"].tolist()

    feats_all = np.stack([np.asarray(enc_zarr[fi], dtype=np.float32)
                          for fi in frame_indices])   # (T, C, 64, 64)

    T_in, T_pred = args.t_in, args.t_pred
    feats_in_t = torch.from_numpy(feats_all[:T_in]).unsqueeze(0).to(device)  # (1, T_in, C, 64, 64)

    model = NeSTLite(c_in=args.c_in, c_mac2=args.c_mac2, d=args.d,
                     n_heads=args.n_heads, n_cross=args.n_cross,
                     p_patch=args.p_patch, t_in=T_in, t_pred=T_pred).to(device)
    ckpt_state = torch.load(args.ckpt, map_location=device)
    model.load_state_dict(ckpt_state)

    enc2_state = torch.load(args.encoder2_ckpt, map_location=device)
    model.core.macro_enc2.load_state_dict(enc2_state)
    model.eval()
    print(f"Loaded: {args.ckpt}")

    with torch.no_grad():
        out = model(feats_in_t, macro_gt=None, ss_prob=0.0)

    pred_lats = out["pred_latents"].squeeze(0).cpu().numpy()   # (T_pred, C, 64, 64)
    gt_lats   = feats_all[T_in:]                               # (T_pred, C, 64, 64)

    # ── Figure 1: channel-mean comparison (6 time steps) ─────────────────────
    show_steps = np.linspace(0, T_pred - 1, 6, dtype=int)

    pred_mean = pred_lats.mean(axis=1)   # (T_pred, 64, 64)
    gt_mean   = gt_lats.mean(axis=1)
    err_mean  = np.abs(pred_mean - gt_mean)

    vmin = min(pred_mean.min(), gt_mean.min())
    vmax = max(pred_mean.max(), gt_mean.max())

    fig, axes = plt.subplots(3, 6, figsize=(20, 9))
    fig.suptitle(f"NeST-Lite — 64×64 Latent Space (channel mean)  |  Typhoon {typhoon_id}",
                 fontsize=13, fontweight="bold")

    row_labels = ["GT latent", "Predicted", "|GT − Pred|"]
    cmaps      = ["RdYlBu_r", "RdYlBu_r", "hot"]

    for col_i, t in enumerate(show_steps):
        arrs = [gt_mean[t], pred_mean[t], err_mean[t]]
        for row_i in range(3):
            ax  = axes[row_i, col_i]
            vn  = vmin if row_i < 2 else 0
            vx  = vmax if row_i < 2 else err_mean[t].max() + 1e-6
            im  = ax.imshow(arrs[row_i], cmap=cmaps[row_i], vmin=vn, vmax=vx, origin="upper")
            ax.set_xticks([]); ax.set_yticks([])
            if col_i == 0:
                ax.set_ylabel(row_labels[row_i], fontsize=9)
            if row_i == 0:
                ax.set_title(f"t+{t+1}h", fontsize=9)
            if col_i == 5:
                fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.tight_layout(rect=[0, 0, 1, 0.97])
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out1 = args.out_dir / f"nest_lite_latent64_{typhoon_id}.png"
    fig.savefig(out1, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out1}")

    # ── Figure 2: all channels at t+1h and t+6h ───────────────────────────────
    C = gt_lats.shape[1]
    n_cols = 8
    n_rows_per = (C + n_cols - 1) // n_cols

    for t_show, label in [(0, "t+1h"), (5, "t+6h")]:
        fig2, axes2 = plt.subplots(n_rows_per * 2, n_cols,
                                   figsize=(n_cols * 2.2, n_rows_per * 2 * 2.2))
        fig2.suptitle(f"NeST-Lite {label} — All {C} channels  |  Typhoon {typhoon_id}",
                      fontsize=12, fontweight="bold")

        for ch in range(C):
            row_gt  = (ch // n_cols) * 2
            row_pr  = row_gt + 1
            col     = ch % n_cols

            g = gt_lats[t_show, ch]
            p = pred_lats[t_show, ch]
            shared_vmin = min(g.min(), p.min())
            shared_vmax = max(g.max(), p.max())

            axes2[row_gt, col].imshow(g, cmap="RdYlBu_r",
                                      vmin=shared_vmin, vmax=shared_vmax, origin="upper")
            axes2[row_pr, col].imshow(p, cmap="RdYlBu_r",
                                      vmin=shared_vmin, vmax=shared_vmax, origin="upper")
            axes2[row_gt, col].set_title(f"ch{ch} GT",   fontsize=6)
            axes2[row_pr, col].set_title(f"ch{ch} Pred", fontsize=6)
            axes2[row_gt, col].set_xticks([]); axes2[row_gt, col].set_yticks([])
            axes2[row_pr, col].set_xticks([]); axes2[row_pr, col].set_yticks([])

        # hide unused axes
        for ch in range(C, n_rows_per * n_cols):
            row_gt = (ch // n_cols) * 2
            axes2[row_gt,   ch % n_cols].axis("off")
            axes2[row_gt+1, ch % n_cols].axis("off")

        fig2.tight_layout(rect=[0, 0, 1, 0.97])
        out2 = args.out_dir / f"nest_lite_channels_{label.replace('+','p')}_{typhoon_id}.png"
        fig2.savefig(out2, dpi=120, bbox_inches="tight")
        plt.close(fig2)
        print(f"Saved: {out2}")

    # ── print per-step MSE in latent space ────────────────────────────────────
    print(f"\nStep  MSE(latent 64×64)")
    print("────  ─────────────────")
    for t in range(T_pred):
        mse = float(np.mean((pred_lats[t] - gt_lats[t]) ** 2))
        print(f"  {t+1:2d}   {mse:.6f}")
    overall = float(np.mean((pred_lats - gt_lats) ** 2))
    print(f"Mean   {overall:.6f}")


if __name__ == "__main__":
    main()
