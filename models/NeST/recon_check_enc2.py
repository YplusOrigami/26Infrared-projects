#!/usr/bin/env python3
"""
MacroEncoder2 重建质量检验。

从 encoded.zarr 取若干帧，经 MacroAE2 (64→16→64) 重建，
对比原始 64×64 latent 与重建 latent，并用原始 MacroDecoder
把两者都解码回 256×256 亮温图像，方便直觉判断。

输出：figures/enc2_recon_check.png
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

from models.NeST.model      import MacroDecoder        # 64x64 latent → 256x256 image
from models.NeST.model_lite import MacroAE2
from models.NeST.dataset    import BT_MEAN, BT_STD


def build_parser():
    p = argparse.ArgumentParser()
    p.add_argument("--ae2-ckpt",  type=Path,
                   default=PROJECT_ROOT / "models" / "checkpoints" / "NeST" / "macro_ae2_best.pt")
    p.add_argument("--dec1-ckpt", type=Path,
                   default=PROJECT_ROOT / "models" / "checkpoints" / "NeST" / "mae_best.pt",
                   help="完整 MacroAE (encoder1+decoder1) 权重，用于把 64x64 latent 解码回图像")
    p.add_argument("--benchmark-dir", type=Path,
                   default=PROJECT_ROOT / "data" / "benchmark" / "typhoon_prediction")
    p.add_argument("--encoded-zarr", type=Path,
                   default=PROJECT_ROOT / "data" / "processed" / "digital_typhoon" / "encoded.zarr")
    p.add_argument("--n-samples", type=int, default=6,
                   help="展示帧数")
    p.add_argument("--out", type=Path,
                   default=PROJECT_ROOT / "figures" / "enc2_recon_check.png")
    p.add_argument("--c-in",   type=int, default=32)
    p.add_argument("--c-mac2", type=int, default=32)
    p.add_argument("--c-mac",  type=int, default=32)
    p.add_argument("--device", default="auto")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)

    device = (torch.device("cuda") if torch.cuda.is_available()
              else torch.device("cpu")) if args.device == "auto" \
             else torch.device(args.device)

    # ── 加载 MacroAE2 ──────────────────────────────────────────────────────────
    ae2 = MacroAE2(c_in=args.c_in, c_mac2=args.c_mac2).to(device)
    ae2.load_state_dict(torch.load(args.ae2_ckpt, map_location=device))
    ae2.eval()
    print(f"MacroAE2 loaded from {args.ae2_ckpt}")

    # ── 加载原版 MacroDecoder (latent 64x64 → 图像 256x256) ───────────────────
    from models.NeST.model import MacroAE as MacroAE1
    mae1 = MacroAE1(c_mac=args.c_mac).to(device)
    mae1.load_state_dict(torch.load(args.dec1_ckpt, map_location=device))
    mae1.eval()
    dec1 = mae1.mac_decoder
    print(f"MacroDecoder (256x256) loaded from {args.dec1_ckpt}")

    # ── 读取 metadata，挑不同台风的帧 ──────────────────────────────────────────
    cfg = yaml.safe_load(open(args.benchmark_dir / "config.yaml"))
    meta_df = pd.read_parquet(args.benchmark_dir / "train.parquet")

    # 每个台风取一帧
    tids = sorted(meta_df["typhoon_id"].unique())[:args.n_samples]
    sample_rows = [meta_df[meta_df["typhoon_id"] == t].iloc[len(meta_df[meta_df["typhoon_id"] == t]) // 2]
                   for t in tids]
    frame_indices = [int(r["frame_idx"]) for r in sample_rows]
    typhoon_ids   = [r["typhoon_id"] for r in sample_rows]

    # ── 从 encoded.zarr 读取 latent 特征 ──────────────────────────────────────
    enc_zarr = zarr.open(str(args.encoded_zarr), mode="r")
    feats = np.stack([np.asarray(enc_zarr[fi], dtype=np.float32) for fi in frame_indices])
    feats_t = torch.from_numpy(feats).to(device)   # (N, C, 64, 64)

    with torch.no_grad():
        # 经过 encoder2 → decoder2 重建 64x64 latent
        recon_t, z16_t = ae2(feats_t)   # recon: (N, C, 64, 64), z16: (N, C_mac2, 16, 16)

        # 用 decoder1 把原始 latent 和重建 latent 都解码成 256x256
        # MacroDecoder 需要 latlon 做 FiLM；用全零（中性值）即可，两者条件一致
        latlon_dummy = torch.zeros(feats_t.size(0), 2, device=device)
        imgs_orig  = dec1(feats_t, latlon_dummy)    # (N, 1, 256, 256)
        imgs_recon = dec1(recon_t, latlon_dummy)    # (N, 1, 256, 256)

    feats_np  = feats_t.cpu().numpy()    # (N, C, 64, 64)
    recon_np  = recon_t.cpu().numpy()
    z16_np    = z16_t.cpu().numpy()      # (N, C_mac2, 16, 16)
    imgs_orig_np  = imgs_orig.cpu().squeeze(1).numpy()   # (N, 256, 256)
    imgs_recon_np = imgs_recon.cpu().squeeze(1).numpy()

    def to_bt(arr):
        return np.clip(arr * BT_STD + BT_MEAN, 200, 320)

    def feat_to_show(arr):
        # 取前3通道 mean 作为可视化
        return arr[:3].mean(0)

    N = len(frame_indices)

    # ── 绘图：5行 N 列 ─────────────────────────────────────────────────────────
    # 行0: 原始 64x64 latent（可视化）
    # 行1: 重建 64x64 latent（可视化）
    # 行2: |原始 - 重建| latent 误差
    # 行3: decoder1(原始 latent) → 256x256 图像
    # 行4: decoder1(重建 latent) → 256x256 图像

    fig, axes = plt.subplots(5, N, figsize=(3.5 * N, 16))
    fig.suptitle("MacroEncoder2 重建质量 (64×64 latent → 16×16 → 64×64)",
                 fontsize=14, y=1.01)

    row_titles = [
        "原始 latent\n(前3ch均值, 64×64)",
        "重建 latent\n(64→16→64)",
        "|原始 − 重建|\n(误差)",
        "解码图像 (原始 latent)\n[K]",
        "解码图像 (重建 latent)\n[K]",
    ]

    for col in range(N):
        orig_vis  = feat_to_show(feats_np[col])
        recon_vis = feat_to_show(recon_np[col])
        err_vis   = np.abs(feats_np[col] - recon_np[col]).mean(0)

        img_o = to_bt(imgs_orig_np[col])
        img_r = to_bt(imgs_recon_np[col])

        vmin_f = min(orig_vis.min(), recon_vis.min())
        vmax_f = max(orig_vis.max(), recon_vis.max())

        tid = typhoon_ids[col]
        axes[0, col].set_title(f"{tid}\nfi={frame_indices[col]}", fontsize=8)

        # Row 0: 原始 latent
        axes[0, col].imshow(orig_vis,  cmap="RdYlBu_r", vmin=vmin_f, vmax=vmax_f)
        axes[0, col].axis("off")

        # Row 1: 重建 latent
        axes[1, col].imshow(recon_vis, cmap="RdYlBu_r", vmin=vmin_f, vmax=vmax_f)
        axes[1, col].axis("off")

        # Row 2: 误差
        im_err = axes[2, col].imshow(err_vis, cmap="hot", vmin=0)
        axes[2, col].axis("off")
        fig.colorbar(im_err, ax=axes[2, col], fraction=0.046, pad=0.04)

        # Row 3: 原始解码图像
        axes[3, col].imshow(img_o, cmap="gray_r", vmin=200, vmax=310)
        axes[3, col].axis("off")

        # Row 4: 重建解码图像
        axes[4, col].imshow(img_r, cmap="gray_r", vmin=200, vmax=310)
        axes[4, col].axis("off")

        # MSE 注释
        mse_lat = float(np.mean((feats_np[col] - recon_np[col]) ** 2))
        mse_img = float(np.mean((img_o - img_r) ** 2))
        axes[4, col].set_xlabel(
            f"latent MSE={mse_lat:.4f}\nimg MSE={mse_img:.1f} K²",
            fontsize=7
        )

    for row, title in enumerate(row_titles):
        axes[row, 0].set_ylabel(title, fontsize=9, labelpad=4)

    plt.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(args.out, dpi=130, bbox_inches="tight")
    print(f"Saved → {args.out}")

    # ── 汇总指标 ───────────────────────────────────────────────────────────────
    all_mse_lat = float(np.mean((feats_np - recon_np) ** 2))
    all_mse_img = float(np.mean((imgs_orig_np - imgs_recon_np) ** 2))
    print(f"\n平均 latent MSE (全 {N} 帧): {all_mse_lat:.5f}")
    print(f"平均 image  MSE (全 {N} 帧): {all_mse_img:.2f} K²  "
          f"(RMSE ≈ {all_mse_img**0.5:.2f} K)")


if __name__ == "__main__":
    main()
