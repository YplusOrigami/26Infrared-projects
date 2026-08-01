#!/usr/bin/env python3
"""
NeST-Lite non-autoregressive (teacher-forced) reconstruction demo.

For each target step t, feed the model the T_in ground-truth frames
immediately preceding t, then predict only the next p_patch frames.
This removes error accumulation and gives an upper-bound estimate of
what the model could achieve with perfect history.

Saves a comparison figure side-by-side with autoregressive results.

Usage
-----
  python models/NeST/recon_demo_nonauto.py
  python models/NeST/recon_demo_nonauto.py --typhoon-id 199815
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
    p.add_argument("--images-zarr", type=Path, default=None)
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
    z  = torch.from_numpy(latents).to(device)
    ll = torch.from_numpy(latlon).to(device)
    with torch.no_grad():
        imgs = decoder(z, ll).squeeze(1).cpu().numpy()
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

    all_ids = sorted(meta_df["typhoon_id"].unique())
    rng = np.random.default_rng(42)
    rng.shuffle(all_ids)
    val_ids = list(all_ids[:max(1, int(len(all_ids) * 0.15))])

    T_in, T_pred, P = args.t_in, args.t_pred, args.p_patch
    need = T_in + T_pred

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

    imgs_bt   = np.clip(np.stack([np.asarray(img_zarr[fi, 0], dtype=np.float32) for fi in fidx]), 200, 320)
    feats_all = np.stack([np.asarray(enc_zarr[fi], dtype=np.float32) for fi in fidx])  # (T_in+T_pred, C, 64, 64)
    latlon_norm = (meta[:, :2] - META_MEAN[:2]) / META_STD[:2]

    # ── load models ─────────────────────────────────────────────────────────────
    model = NeSTLite(c_in=args.c_in, c_mac2=args.c_mac2, d=args.d,
                     n_heads=args.n_heads, n_cross=args.n_cross,
                     p_patch=P, t_in=T_in, t_pred=T_pred).to(device)
    model.load_state_dict(torch.load(args.ckpt, map_location=device))
    model.core.macro_enc2.load_state_dict(torch.load(args.encoder2_ckpt, map_location=device))
    model.eval()

    mae = MacroAE(c_mac=args.c_mac).to(device)
    mae.load_state_dict(torch.load(args.mae_ckpt, map_location=device))
    decoder = mae.mac_decoder
    decoder.eval()
    print(f"Models loaded.")

    # ── autoregressive inference (standard) ─────────────────────────────────────
    with torch.no_grad():
        out_ar = model(
            torch.from_numpy(feats_all[:T_in]).unsqueeze(0).to(device),
            macro_gt=None, ss_prob=0.0,
        )
    pred_ar = out_ar["pred_latents"].squeeze(0).cpu().numpy()   # (T_pred, C, 64, 64)

    # ── non-autoregressive (teacher-forced) inference ───────────────────────────
    # For step t (0-indexed in target), input = feats_all[t : t+T_in].
    # We predict p_patch frames at a time, taking only the first frame of each batch.
    pred_nonauto = np.zeros_like(pred_ar)   # (T_pred, C, 64, 64)

    with torch.no_grad():
        for t in range(T_pred):
            # window of T_in GT frames ending just before target frame t
            win_start = t  # absolute index in feats_all (feats_all[0] = first input frame)
            win_end   = win_start + T_in
            window = feats_all[win_start:win_end]   # (T_in, C, 64, 64)
            inp = torch.from_numpy(window).unsqueeze(0).to(device)  # (1, T_in, C, 64, 64)
            out_t = model(inp, macro_gt=None, ss_prob=0.0)
            # take only the first predicted frame (t+1 relative to window end)
            pred_nonauto[t] = out_t["pred_latents"][0, 0].cpu().numpy()

    # ── decode all to 256×256 ───────────────────────────────────────────────────
    ll_tgt = latlon_norm[T_in:]
    gt_lats = feats_all[T_in:]

    gt_imgs     = decode_latents(decoder, gt_lats,      ll_tgt, device)
    ar_imgs     = decode_latents(decoder, pred_ar,      ll_tgt, device)
    nonauto_imgs= decode_latents(decoder, pred_nonauto, ll_tgt, device)
    gt_raw      = imgs_bt[T_in:]

    # ── figure: 5 rows × 6 steps ────────────────────────────────────────────────
    show_steps = np.linspace(0, T_pred - 1, 6, dtype=int)
    cmap = "RdBu_r"
    vmin, vmax = 200, 320

    row_labels = [
        "GT (raw image)",
        "GT decoded",
        "AR pred decoded",
        "Non-AR pred decoded",
        "|AR - GT decoded|  /  |Non-AR - GT decoded|",
    ]

    fig, axes = plt.subplots(5, 6, figsize=(20, 16))
    fig.suptitle(f"NeST-Lite: AR vs Non-AR Reconstruction — Typhoon {typhoon_id}",
                 fontsize=13, fontweight="bold")

    for col_i, t in enumerate(show_steps):
        diff_ar     = np.abs(ar_imgs[t]      - gt_imgs[t])
        diff_nonauto= np.abs(nonauto_imgs[t] - gt_imgs[t])
        # show AR diff and non-AR diff stacked vertically in row 4 via color split
        # → just show non-AR diff in row 4 (AR diff already visible by eye)
        arrs     = [gt_raw[t], gt_imgs[t], ar_imgs[t], nonauto_imgs[t], diff_nonauto]
        cmaps_r  = [cmap, cmap, cmap, cmap, "hot"]
        vns      = [vmin, vmin, vmin, vmin, 0]
        vxs      = [vmax, vmax, vmax, vmax, max(diff_ar.max(), diff_nonauto.max()) + 1e-3]

        for row_i in range(5):
            ax = axes[row_i, col_i]
            im = ax.imshow(arrs[row_i], cmap=cmaps_r[row_i],
                           vmin=vns[row_i], vmax=vxs[row_i], origin="upper")
            ax.set_xticks([]); ax.set_yticks([])
            if col_i == 0:
                ax.set_ylabel(row_labels[row_i], fontsize=7.5)
            if row_i == 0:
                ax.set_title(f"t+{t+1}h", fontsize=9)
            if col_i == 5:
                fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.tight_layout(rect=[0, 0, 1, 0.97])
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out_dir / f"nest_lite_nonauto_{typhoon_id}.png"
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved: {out_path}")

    # ── per-step RMSE comparison ─────────────────────────────────────────────────
    print(f"\nStep  RMSE-AR (K)  RMSE-NonAR (K)  improvement")
    print("────  ──────────  ──────────────  ───────────")
    for t in range(T_pred):
        rmse_ar  = float(np.sqrt(np.mean((ar_imgs[t]      - gt_imgs[t])**2)))
        rmse_na  = float(np.sqrt(np.mean((nonauto_imgs[t] - gt_imgs[t])**2)))
        delta    = rmse_ar - rmse_na
        print(f"  {t+1:2d}   {rmse_ar:8.3f}    {rmse_na:10.3f}    {delta:+.3f}")
    mean_ar = float(np.sqrt(np.mean((ar_imgs - gt_imgs)**2)))
    mean_na = float(np.sqrt(np.mean((nonauto_imgs - gt_imgs)**2)))
    print(f"Mean  {mean_ar:8.3f}    {mean_na:10.3f}    {mean_ar-mean_na:+.3f}")


if __name__ == "__main__":
    main()
