#!/usr/bin/env python3
"""
NeST fast training script.

Identical to train.py but uses pre-encoded node features (node_features.zarr)
to skip the frozen NodeEncoder in the training loop, cutting per-epoch time
by ~60-70%.

Prerequisites
-------------
  1. Pre-train MacroEncoder:
       python models/NeST/pretrain_encoder.py
  2. Pre-train NodeEncoder:
       python models/NeST/pretrain_node_encoder.py
  3. Encode node features:
       python models/NeST/encode_node_features.py
  4. Run this script.

Usage
-----
  python models/NeST/train_fast.py \\
      --encoder-ckpt      models/checkpoints/NeST/mae_encoder_only.pt \\
      --node-encoder-ckpt models/checkpoints/NeST/node_encoder_only.pt \\
      --epochs 60 --batch-size 16 --lam-mac 0.1
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from models.NeST.dataset_fast import TyphoonNeSTFast, make_splits_fast
from models.NeST.model        import NeST, gradient_loss, fft_magnitude_loss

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


class Logger:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._f = open(path, "w", buffering=1)

    def write(self, line: str) -> None:
        print(line)
        self._f.write(line + "\n")

    def close(self) -> None:
        self._f.close()


def make_scheduler(optimiser, total_epochs: int, warmup_epochs: int):
    def lr_lambda(ep: int) -> float:
        if ep < warmup_epochs:
            return (ep + 1) / warmup_epochs
        prog = (ep - warmup_epochs) / max(1, total_epochs - warmup_epochs)
        return 0.5 * (1.0 + math.cos(math.pi * prog))
    return torch.optim.lr_scheduler.LambdaLR(optimiser, lr_lambda)


# ── Single epoch ──────────────────────────────────────────────────────────────

def run_epoch(
    model:     NeST,
    loader:    DataLoader,
    optimiser: torch.optim.Optimizer | None,
    device:    torch.device,
    *,
    lam_img:  float = 1.0,
    lam_ll:   float = 1.0,
    lam_mac:  float = 0.1,
    lam_grad: float = 1.0,
    lam_fft:  float = 0.1,
    ss_prob:  float = 0.0,
    desc:     str   = "",
) -> dict[str, float]:

    training = optimiser is not None
    model.train(training)
    mse = nn.MSELoss()

    totals: dict[str, float] = {k: 0.0 for k in ["loss", "img", "latlon", "macro", "grad", "fft"]}
    N = 0

    pbar = _pbar(loader, desc=desc, leave=False, bar_format="{l_bar}{bar:24}{r_bar}")

    with torch.set_grad_enabled(training):
        for batch in pbar:
            node_in    = batch.node_in.to(device)        # (B, T_in, d, 256, 256)
            macro_in   = batch.macro_in.to(device)       # (B, T_in, c_mac, 64, 64)
            macro_tgt  = batch.macro_tgt.to(device)      # (B, T_pred, c_mac, 64, 64)
            imgs_in    = batch.images_in.to(device)      # (B, T_in, 1, 256, 256)
            meta_in    = batch.meta_in.to(device)        # (B, T_in, 4)
            imgs_tgt   = batch.images_tgt.to(device)     # (B, T_pred, 1, 256, 256)
            ll_tgt     = batch.meta_tgt_abs.to(device)   # (B, T_pred, 2)
            B = imgs_in.size(0)

            macro_gt = macro_tgt  # pre-encoded, no _encode_frames needed

            out = model(imgs_in, meta_in, ss_prob=ss_prob,
                        node_in=node_in,
                        macro_past_in=macro_in,
                        macro_gt_in=macro_gt)

            pred_imgs  = out["pred_images"]   # (B, T_pred, 1, 256, 256)
            pred_ll    = out["pred_latlon"]   # (B, T_pred, 2)
            macro_pred = out["macro_pred"]    # (B, T_pred, C_mac, 64, 64)

            B_T = B * imgs_tgt.size(1)
            pi  = pred_imgs.view(B_T, 1, 256, 256)
            ti  = imgs_tgt.view(B_T, 1, 256, 256)

            l_img  = mse(pi, ti)
            l_ll   = mse(pred_ll, batch.meta_tgt_abs.to(device))
            l_mac  = mse(macro_pred, macro_gt)
            l_grad = gradient_loss(pi, ti)      if lam_grad > 0 else pi.new_tensor(0.)
            l_fft  = fft_magnitude_loss(pi, ti) if lam_fft  > 0 else pi.new_tensor(0.)
            loss   = (lam_img  * l_img
                    + lam_ll   * l_ll
                    + lam_mac  * l_mac
                    + lam_grad * l_grad
                    + lam_fft  * l_fft)

            if training:
                optimiser.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                if torch.isfinite(loss):
                    optimiser.step()
                else:
                    optimiser.zero_grad()

            if torch.isfinite(loss):
                totals["loss"]   += loss.item()   * B
                totals["img"]    += l_img.item()  * B
                totals["latlon"] += l_ll.item()   * B
                totals["macro"]  += l_mac.item()  * B
                totals["grad"]   += l_grad.item() * B
                totals["fft"]    += l_fft.item()  * B
                N += B

            if hasattr(pbar, "set_postfix"):
                pbar.set_postfix(loss=f"{loss.item():.4f}", ss=f"{ss_prob:.2f}")

    n = max(N, 1)
    return {k: v / n for k, v in totals.items()}


# ── CLI ───────────────────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="nest_train_fast",
                                description="NeST fast training (pre-encoded node features).")
    p.add_argument("--benchmark-dir", type=Path,
                   default=PROJECT_ROOT / "data" / "benchmark" / "typhoon_prediction")
    p.add_argument("--node-zarr", type=Path,
                   default=PROJECT_ROOT / "data" / "processed" / "digital_typhoon" / "node_features.zarr",
                   help="pre-encoded node features from encode_node_features.py")
    p.add_argument("--macro-zarr", type=Path,
                   default=PROJECT_ROOT / "data" / "processed" / "digital_typhoon" / "macro_features.zarr",
                   help="pre-encoded macro features from encode_macro_features.py")
    p.add_argument("--ckpt-dir", type=Path,
                   default=PROJECT_ROOT / "models" / "checkpoints" / "NeST")
    p.add_argument("--log-dir",  type=Path,
                   default=PROJECT_ROOT / "logs" / "NeST")

    p.add_argument("--epochs",      type=int,   default=60)
    p.add_argument("--batch-size",  type=int,   default=16)
    p.add_argument("--lr",          type=float, default=6e-4)
    p.add_argument("--weight-decay",type=float, default=1e-4)
    p.add_argument("--ss-max",      type=float, default=0.5)

    p.add_argument("--lam-img",  type=float, default=1.0)
    p.add_argument("--lam-ll",   type=float, default=1.0)
    p.add_argument("--lam-mac",  type=float, default=0.1)
    p.add_argument("--lam-grad", type=float, default=1.0)
    p.add_argument("--lam-fft",  type=float, default=0.1)

    p.add_argument("--c-mac",   type=int, default=32)
    p.add_argument("--d-cross", type=int, default=64)
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--n-cross", type=int, default=4)
    p.add_argument("--K",       type=int, default=4)

    p.add_argument("--save-every",  type=int, default=10)
    p.add_argument("--device",      default="auto")
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--encoder-ckpt",      type=Path, default=None,
                   help="mae_encoder_only.pt — loaded and frozen")
    p.add_argument("--node-encoder-ckpt", type=Path, default=None,
                   help="node_encoder_only.pt — loaded and frozen")
    return p


# ── Main ──────────────────────────────────────────────────────────────────────

def main(argv=None):
    args   = build_parser().parse_args(argv)
    device = resolve_device(args.device)

    # ── Data ─────────────────────────────────────────────────────────────────
    cfg_path = args.benchmark_dir / "config.yaml"
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)
    processed_dir   = Path(cfg["processed_dir"])
    images_zarr     = processed_dir / "images.zarr"
    meta_df         = pd.read_parquet(args.benchmark_dir / "train.parquet")

    t_in   = cfg["params"]["input_frames"]
    t_pred = cfg["params"]["predict_frames"]

    train_ds, val_ds = make_splits_fast(
        meta_df, images_zarr, args.node_zarr, args.macro_zarr,
        t_in=t_in, t_pred=t_pred,
    )

    dl_kw = dict(num_workers=args.num_workers, pin_memory=True,
                 persistent_workers=(args.num_workers > 0),
                 prefetch_factor=2 if args.num_workers > 0 else None)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                              shuffle=True, drop_last=True, **dl_kw)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size,
                              shuffle=False, **dl_kw)

    # ── Model ─────────────────────────────────────────────────────────────────
    model = NeST(
        c_mac=args.c_mac, d=args.d_cross, n_heads=args.n_heads,
        n_cross=args.n_cross, K=args.K, p_patch=3,
        t_in=t_in, t_pred=t_pred,
    ).to(device)

    if args.encoder_ckpt is not None:
        if not args.encoder_ckpt.exists():
            print(f"ERROR: --encoder-ckpt not found: {args.encoder_ckpt}"); sys.exit(1)
        model.mac_encoder.load_state_dict(
            torch.load(args.encoder_ckpt, map_location=device))
        for p in model.mac_encoder.parameters():
            p.requires_grad = False

    if args.node_encoder_ckpt is not None:
        if not args.node_encoder_ckpt.exists():
            print(f"ERROR: --node-encoder-ckpt not found: {args.node_encoder_ckpt}"); sys.exit(1)
        model.nest_core.node_encoder.load_state_dict(
            torch.load(args.node_encoder_ckpt, map_location=device))
        for p in model.nest_core.node_encoder.parameters():
            p.requires_grad = False

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    # ── Logging ───────────────────────────────────────────────────────────────
    ts  = datetime.now().strftime("%Y%m%d_%H%M%S")
    log = Logger(args.log_dir / f"nest_fast_{ts}.log")
    log.write(f"NeST-Fast  device={device}  trainable_params={n_params:,}")
    log.write(f"node_zarr={args.node_zarr}")
    log.write(f"macro_zarr={args.macro_zarr}")
    log.write(f"train={len(train_ds):,}  val={len(val_ds):,}  "
              f"batch={args.batch_size}  lr={args.lr}")
    log.write(f"Loss: lam_img={args.lam_img}  lam_ll={args.lam_ll}  "
              f"lam_mac={args.lam_mac}  lam_grad={args.lam_grad}  lam_fft={args.lam_fft}")
    if args.encoder_ckpt:
        log.write(f"MacroEncoder frozen: {args.encoder_ckpt}")
    if args.node_encoder_ckpt:
        log.write(f"NodeEncoder  frozen: {args.node_encoder_ckpt}")
    log.write("")

    opt   = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr, weight_decay=args.weight_decay,
    )
    sched = make_scheduler(opt, args.epochs, warmup_epochs=max(1, args.epochs // 10))

    args.ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_val = float("inf")

    hdr = (f"{'Ep':>4}  {'tr_loss':>8}  {'tr_img':>7}  {'tr_ll':>6}  "
           f"{'tr_mac':>6}  {'tr_grad':>7}  {'tr_fft':>6}  "
           f"{'va_loss':>8}  {'va_img':>7}  {'va_ll':>6}  "
           f"{'lr':>8}  {'ss':>5}  {'time':>8}  {'ETA':>9}")
    log.write(hdr)
    log.write("─" * len(hdr))

    t0 = time.time()

    for ep in range(1, args.epochs + 1):
        ss_prob = args.ss_max * (ep - 1) / max(1, args.epochs - 1)
        t_ep    = time.time()

        tr = run_epoch(model, train_loader, opt, device,
                       lam_img=args.lam_img, lam_ll=args.lam_ll,
                       lam_mac=args.lam_mac, lam_grad=args.lam_grad,
                       lam_fft=args.lam_fft, ss_prob=ss_prob,
                       desc=f"train ep{ep}")
        va = run_epoch(model, val_loader, None, device,
                       lam_img=args.lam_img, lam_ll=args.lam_ll,
                       lam_mac=args.lam_mac, lam_grad=args.lam_grad,
                       lam_fft=args.lam_fft, desc=f"val ep{ep}")
        sched.step()

        ep_t    = time.time() - t_ep
        elapsed = time.time() - t0
        eta     = elapsed / ep * (args.epochs - ep)
        lr_cur  = sched.get_last_lr()[0]

        improved = va["loss"] < best_val
        if improved:
            best_val = va["loss"]
            torch.save(model.state_dict(), args.ckpt_dir / "nest_fast_best.pt")

        mark = " ✓" if improved else ""
        log.write(
            f"{ep:>4}  {tr['loss']:>8.4f}  {tr['img']:>7.4f}  {tr['latlon']:>6.4f}  "
            f"{tr['macro']:>6.4f}  {tr['grad']:>7.4f}  {tr['fft']:>6.4f}  "
            f"{va['loss']:>8.4f}  {va['img']:>7.4f}  {va['latlon']:>6.4f}  "
            f"{lr_cur:>8.2e}  {ss_prob:>5.2f}  {_fmt(ep_t):>8}  {_fmt(eta):>9}{mark}"
        )

        if ep % args.save_every == 0:
            torch.save(model.state_dict(), args.ckpt_dir / f"nest_fast_ep{ep}.pt")

    log.write(f"\nDone. Best val_loss={best_val:.4f}")
    log.close()


if __name__ == "__main__":
    main()
