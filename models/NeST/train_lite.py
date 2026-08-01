#!/usr/bin/env python3
"""
NeST-Lite training script.

Works in the pre-encoded 64×64 latent space — no 256×256 images during training.

Prerequisites
-------------
  1. Pre-train MacroEncoder:
       python models/NeST/pretrain_encoder.py
  2. Encode dataset:
       python models/NeST/encode_dataset.py
  3. Run this script.

Loss
----
  L = lam_lat * MSE(pred_latent, tgt_latent)
    + lam_ll  * MSE(pred_latlon, tgt_latlon)
    + lam_mac * MSE(macro_pred, macro_gt)
    + lam_grad * latent_gradient_loss

  (No lam_fft term — latent space is already compressed, FFT loss less meaningful.)

Checkpoint naming
-----------------
  models/checkpoints/NeST/nest_lite_best.pt
  models/checkpoints/NeST/nest_lite_ep{N}.pt

Usage
-----
  python models/NeST/train_lite.py
  python models/NeST/train_lite.py \\
      --epochs 60 --batch-size 16 --lr 6e-4 \\
      --lam-lat 1.0 --lam-ll 1.0 --lam-mac 0.01 --lam-grad 0.5
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from models.NeST.dataset_lite import TyphoonNeSTLite, make_splits_lite
from models.NeST.model_lite   import NeSTLite, latent_gradient_loss

try:
    from tqdm import tqdm as _tqdm
    def _pbar(it, **kw): return _tqdm(it, **kw)
except ImportError:
    def _pbar(it, **kw): return it


# ── Utilities ─────────────────────────────────────────────────────────────────

def _fmt(secs: float) -> str:
    s = int(secs)
    h, r = divmod(s, 3600); m, s = divmod(r, 60)
    return f"{h}h{m:02d}m{s:02d}s" if h else f"{m}m{s:02d}s"


def resolve_device(arg: str) -> torch.device:
    if arg != "auto":
        return torch.device(arg)
    if torch.cuda.is_available():
        return torch.device("cuda")
    try:
        if torch.backends.mps.is_available():
            return torch.device("mps")
    except AttributeError:
        pass
    return torch.device("cpu")


# ── Single epoch ──────────────────────────────────────────────────────────────

def run_epoch(
    model:     NeSTLite,
    loader:    DataLoader,
    optimiser: torch.optim.Optimizer | None,
    device:    torch.device,
    *,
    lam_lat:   float = 1.0,
    lam_ll:    float = 1.0,
    lam_mac:   float = 0.01,
    lam_grad:  float = 0.5,
    ss_prob:   float = 0.0,
    desc:      str   = "",
) -> dict[str, float]:

    training = optimiser is not None
    model.train(training)
    mse = nn.MSELoss()

    totals: dict[str, float] = {k: 0.0 for k in ["loss", "lat", "ll", "mac", "grad"]}
    N = 0
    n_batches = len(loader)
    # 训练时只统计后 20% 的 batch，避免早期高 loss 拉高均值
    warmup_batches = int(n_batches * 0.8) if training else 0

    pbar = _pbar(loader, desc=desc, leave=False,
                 bar_format="{l_bar}{bar:24}{r_bar}")

    with torch.set_grad_enabled(training):
        for batch_idx, batch in enumerate(pbar):
            feats_in  = batch.feats_in.to(device)      # (B, T_in, C, 64, 64)
            feats_tgt = batch.feats_tgt.to(device)     # (B, T_pred, C, 64, 64)
            ll_tgt    = batch.meta_tgt_abs.to(device)  # (B, T_pred, 2)
            B = feats_in.size(0)

            # Compute macro GT from target latents using MacroEncoder2
            with torch.no_grad():
                B_T = B * feats_tgt.size(1)
                flt = feats_tgt.reshape(B_T, *feats_tgt.shape[2:])
                mac_gt_flat = model.core.macro_enc2(flt)          # (B*T, C_mac2, 16, 16)
                macro_gt = mac_gt_flat.reshape(
                    B, feats_tgt.size(1), model.c_mac2, 16, 16
                ).detach()                                          # (B, T_pred, C_mac2, 16, 16)

            out = model(feats_in, macro_gt=macro_gt, ss_prob=ss_prob)

            pred_lats = out["pred_latents"]   # (B, T_pred, C, 64, 64)
            pred_ll   = out["pred_latlon"]    # (B, T_pred, 2)
            mac_pred  = out["macro_pred"]     # (B, T_pred, C_mac2, 16, 16)

            B_T2 = B * feats_tgt.size(1)
            pl   = pred_lats.reshape(B_T2, *pred_lats.shape[2:])
            tl   = feats_tgt.reshape(B_T2, *feats_tgt.shape[2:])

            l_lat  = mse(pl, tl)
            l_ll   = mse(pred_ll, ll_tgt)
            l_mac  = mse(mac_pred, macro_gt)
            l_grad = latent_gradient_loss(pl, tl) if lam_grad > 0 else pl.new_tensor(0.)

            loss = (lam_lat  * l_lat
                  + lam_ll   * l_ll
                  + lam_mac  * l_mac
                  + lam_grad * l_grad)

            if training:
                optimiser.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                if torch.isfinite(loss) and loss.item() < 1e6:
                    optimiser.step()
                else:
                    optimiser.zero_grad()

            if torch.isfinite(loss) and loss.item() < 1e6:
                if batch_idx >= warmup_batches:
                    totals["loss"] += loss.item()  * B
                    totals["lat"]  += l_lat.item() * B
                    totals["ll"]   += l_ll.item()  * B
                    totals["mac"]  += l_mac.item() * B
                    totals["grad"] += l_grad.item()* B
                    N += B

            if hasattr(pbar, "set_postfix"):
                pbar.set_postfix(loss=f"{loss.item():.4f}", ss=f"{ss_prob:.2f}")

    n = max(N, 1)
    return {k: v / n for k, v in totals.items()}


# ── LR schedule ───────────────────────────────────────────────────────────────

def make_scheduler(optimiser, total_epochs: int, warmup_epochs: int):
    def lr_lambda(ep: int) -> float:
        if ep < warmup_epochs:
            return (ep + 1) / warmup_epochs
        prog = (ep - warmup_epochs) / max(1, total_epochs - warmup_epochs)
        return 0.5 * (1.0 + math.cos(math.pi * prog))
    return torch.optim.lr_scheduler.LambdaLR(optimiser, lr_lambda)


# ── Logging ───────────────────────────────────────────────────────────────────

class Logger:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._f = open(path, "w", buffering=1)

    def write(self, line: str) -> None:
        print(line)
        self._f.write(line + "\n")

    def close(self) -> None:
        self._f.close()


# ── Main ──────────────────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="nest_lite_train",
                                description="NeST-Lite latent-space training.")
    # Paths
    p.add_argument("--benchmark-dir", type=Path,
                   default=PROJECT_ROOT / "data" / "benchmark" / "typhoon_prediction")
    p.add_argument("--encoded-zarr", type=Path,
                   default=PROJECT_ROOT / "data" / "processed" / "digital_typhoon" / "encoded.zarr",
                   help="path to pre-encoded 64x64 latent features (from encode_dataset.py)")
    p.add_argument("--ckpt-dir", type=Path,
                   default=PROJECT_ROOT / "models" / "checkpoints" / "NeST")
    p.add_argument("--log-dir",  type=Path,
                   default=PROJECT_ROOT / "logs" / "NeST")

    # Training hyper-params
    p.add_argument("--epochs",      type=int,   default=60)
    p.add_argument("--batch-size",  type=int,   default=16)
    p.add_argument("--lr",          type=float, default=6e-4)
    p.add_argument("--weight-decay",type=float, default=1e-4)
    p.add_argument("--ss-max",      type=float, default=0.5,
                   help="max scheduled-sampling probability (linearly ramped)")

    # Loss weights
    p.add_argument("--lam-lat",  type=float, default=1.0,
                   help="latent MSE weight (main prediction loss)")
    p.add_argument("--lam-ll",   type=float, default=1.0)
    p.add_argument("--lam-mac",  type=float, default=0.1)
    p.add_argument("--lam-grad", type=float, default=0.5,
                   help="spatial gradient loss weight (latent space)")

    # Model hyper-params
    p.add_argument("--c-in",    type=int, default=32,
                   help="channels of pre-encoded latent (must match MacroEncoder c_mac)")
    p.add_argument("--c-mac2",  type=int, default=32,
                   help="MacroEncoder2 output channels (16x16 macro tokens)")
    p.add_argument("--d",       type=int, default=128,
                   help="hidden dim for cross-attention")
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--n-cross", type=int, default=4)
    p.add_argument("--dropout", type=float, default=0.0)

    # Misc
    p.add_argument("--save-every",   type=int,  default=10)
    p.add_argument("--eval-only",    action="store_true")
    p.add_argument("--device",       default="auto")
    p.add_argument("--num-workers",  type=int,  default=8)
    p.add_argument("--encoder2-ckpt", type=Path, default=None,
                   help="预训练好的 MacroEncoder2 权重路径（macro_enc2_only.pt）；"
                        "加载后冻结，主训练只更新 CrossScaleBlock + 解码头")
    return p


def main(argv=None):
    args   = build_parser().parse_args(argv)
    device = resolve_device(args.device)

    # ── Data ─────────────────────────────────────────────────────────────────
    cfg_path = args.benchmark_dir / "config.yaml"
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)
    processed_dir = Path(cfg["processed_dir"])
    meta_df = pd.read_parquet(processed_dir / "metadata.parquet")

    # Filter to only frames that appear in benchmark (train+val+test splits)
    bench_df = pd.read_parquet(args.benchmark_dir / "train.parquet")
    # Use full metadata parquet for lat/lon lookup; filter IDs from benchmark
    valid_ids = bench_df["typhoon_id"].unique()
    meta_df = meta_df[meta_df["typhoon_id"].isin(valid_ids)].copy()

    train_ds, val_ds = make_splits_lite(
        meta_df, args.encoded_zarr,
        t_in=6, t_pred=12, val_ratio=0.15, seed=42,
    )

    dl_kw = dict(num_workers=args.num_workers, pin_memory=True,
                 persistent_workers=(args.num_workers > 0), prefetch_factor=2 if args.num_workers > 0 else None)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              drop_last=True, **dl_kw)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size, shuffle=False,
                              **dl_kw)

    # ── Model ────────────────────────────────────────────────────────────────
    model = NeSTLite(
        c_in    = args.c_in,
        c_mac2  = args.c_mac2,
        d       = args.d,
        n_heads = args.n_heads,
        n_cross = args.n_cross,
        p_patch = 3,
        t_in    = 6,
        t_pred  = 12,
        dropout = args.dropout,
    ).to(device)

    # 加载并冻结预训练好的 MacroEncoder2
    if args.encoder2_ckpt is not None:
        enc2_state = torch.load(args.encoder2_ckpt, map_location=device)
        model.core.macro_enc2.load_state_dict(enc2_state)
        for p in model.core.macro_enc2.parameters():
            p.requires_grad_(False)
        enc2_frozen = True
    else:
        enc2_frozen = False

    n_params       = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_params_total = sum(p.numel() for p in model.parameters())

    # ── Logging ──────────────────────────────────────────────────────────────
    ts  = datetime.now().strftime("%Y%m%d_%H%M%S")
    log = Logger(args.log_dir / f"nest_lite_{ts}.log")
    log.write(f"NeST-Lite 主训练  device={device}  "
              f"可训练参数={n_params:,}  总参数={n_params_total:,}")
    log.write(f"c_in={args.c_in}  c_mac2={args.c_mac2}  d={args.d}  "
              f"n_heads={args.n_heads}  n_cross={args.n_cross}")
    log.write(f"train={len(train_ds):,}  val={len(val_ds):,}  "
              f"batch={args.batch_size}  lr={args.lr}")
    log.write(f"encoded_zarr={args.encoded_zarr}")
    if enc2_frozen:
        log.write(f"MacroEncoder2 已冻结，权重来自: {args.encoder2_ckpt}")
    else:
        log.write("警告：未指定 --encoder2-ckpt，MacroEncoder2 从随机初始化开始训练")
    log.write("")

    if args.eval_only:
        best_ckpt = args.ckpt_dir / "nest_lite_best.pt"
        if best_ckpt.exists():
            model.load_state_dict(torch.load(best_ckpt, map_location=device))
            log.write(f"Loaded {best_ckpt}")
        val_m = run_epoch(model, val_loader, None, device,
                          lam_lat=args.lam_lat, lam_ll=args.lam_ll,
                          lam_mac=args.lam_mac, lam_grad=args.lam_grad,
                          desc="eval")
        log.write(f"val  loss={val_m['loss']:.4f}  lat={val_m['lat']:.4f}  "
                  f"ll={val_m['ll']:.4f}  mac={val_m['mac']:.4f}")
        log.close()
        return

    # ── Optimiser & scheduler ────────────────────────────────────────────────
    opt  = torch.optim.AdamW(model.parameters(), lr=args.lr,
                              weight_decay=args.weight_decay)
    sched = make_scheduler(opt, args.epochs, warmup_epochs=5)

    best_val  = float("inf")
    ckpt_dir  = args.ckpt_dir
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    hdr = (f"{'ep':>4}  {'tr_loss':>8}  {'tr_lat':>7}  {'tr_ll':>7}  "
           f"{'tr_mac':>7}  {'va_loss':>8}  {'va_lat':>7}  {'va_ll':>7}  "
           f"{'va_mac':>7}  {'lr':>8}  {'eta':>10}")
    log.write(hdr)
    log.write("─" * len(hdr))

    t0 = time.time()

    for ep in range(1, args.epochs + 1):
        # Linearly ramp scheduled-sampling probability:
        # ss_prob = probability of using the model's own prediction as Z_guide.
        # Starts at 0 (always GT) and ramps up to ss_max (mostly self-predicted),
        # closing the train/inference gap as training progresses.
        ss_prob = args.ss_max * (ep - 1) / max(1, args.epochs - 1)

        tr_m = run_epoch(model, train_loader, opt, device,
                         lam_lat=args.lam_lat, lam_ll=args.lam_ll,
                         lam_mac=args.lam_mac, lam_grad=args.lam_grad,
                         ss_prob=ss_prob,
                         desc=f"train ep{ep}")
        va_m = run_epoch(model, val_loader, None, device,
                         lam_lat=args.lam_lat, lam_ll=args.lam_ll,
                         lam_mac=args.lam_mac, lam_grad=args.lam_grad,
                         desc=f"val ep{ep}")
        sched.step()

        lr_cur = sched.get_last_lr()[0]
        elapsed = time.time() - t0
        eta = elapsed / ep * (args.epochs - ep)

        # Save best
        improved = va_m["loss"] < best_val
        if improved:
            best_val = va_m["loss"]
            torch.save(model.state_dict(), ckpt_dir / "nest_lite_best.pt")

        mark = " ✓" if improved else ""
        line = (f"{ep:4d}  {tr_m['loss']:8.4f}  {tr_m['lat']:7.4f}  {tr_m['ll']:7.4f}  "
                f"{tr_m['mac']:7.5f}  {va_m['loss']:8.4f}  {va_m['lat']:7.4f}  "
                f"{va_m['ll']:7.4f}  {va_m['mac']:7.5f}  {lr_cur:.2e}  {_fmt(eta):>10}{mark}")
        log.write(line)

        # Periodic checkpoint
        if ep % args.save_every == 0:
            torch.save(model.state_dict(), ckpt_dir / f"nest_lite_ep{ep}.pt")

    log.write(f"\nTraining complete. Best val_loss={best_val:.4f}")
    log.close()


if __name__ == "__main__":
    main()
