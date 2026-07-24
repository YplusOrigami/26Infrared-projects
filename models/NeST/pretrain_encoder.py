#!/usr/bin/env python3
"""
Self-supervised pre-training for MacroEncoder via image reconstruction.

Loss:
  L = MSE(recon, img) + lam_grad * gradient_loss(recon, img)

The full MacroAE state_dict (encoder + decoder) is saved after training.
Only the encoder weights are loaded into NeST via --encoder-ckpt.

Usage
-----
  python models/NeST/pretrain_encoder.py

  # Custom settings
  python models/NeST/pretrain_encoder.py --epochs 30 --batch-size 64 --c-mac 32

  # Resume from checkpoint
  python models/NeST/pretrain_encoder.py --resume models/checkpoints/NeST/mae_best.pt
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
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from models.NeST.dataset import (
    TyphoonNeST, make_splits,
    BT_MEAN, BT_STD, LAT_MEAN, LAT_STD, LON_MEAN, LON_STD,
    META_MEAN, META_STD,
)
from models.NeST.model import MacroAE, gradient_loss

try:
    from tqdm import tqdm as _tqdm
    def _pbar(it, **kw): return _tqdm(it, **kw)
except ImportError:
    def _pbar(it, **kw): return it


# ── Flat image dataset (single frames, no sliding window) ─────────────────────

class FlatFrameDataset(Dataset):
    """
    One sample = one frame (img, latlon).
    Much larger than the sliding-window dataset — all frames are usable.
    """

    def __init__(self, meta_df: pd.DataFrame, zarr_path: Path,
                 typhoon_ids: list[str] | None = None):
        import zarr as _zarr
        self.zarr  = _zarr.open(str(zarr_path))
        ids = typhoon_ids if typhoon_ids is not None \
              else meta_df["typhoon_id"].unique().tolist()
        sub = meta_df[meta_df["typhoon_id"].isin(ids)]
        self.frame_idx = sub["frame_idx"].tolist()
        self._meta     = meta_df.set_index("frame_idx")

    def __len__(self) -> int:
        return len(self.frame_idx)

    def __getitem__(self, i: int):
        fi  = self.frame_idx[i]
        raw = np.asarray(self.zarr[fi, 0], dtype=np.float32)
        img = torch.from_numpy((raw[None] - BT_MEAN) / BT_STD)   # (1, H, W)

        r      = self._meta.loc[fi]
        lat_n  = (r["lat"] - LAT_MEAN) / LAT_STD
        lon_n  = (r["lon"] - LON_MEAN) / LON_STD
        latlon = torch.tensor([lat_n, lon_n], dtype=torch.float32)
        return img, latlon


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


def make_scheduler(opt, total_epochs: int, warmup_epochs: int):
    def lr_lambda(ep: int) -> float:
        if ep < warmup_epochs:
            return (ep + 1) / warmup_epochs
        prog = (ep - warmup_epochs) / max(1, total_epochs - warmup_epochs)
        return 0.5 * (1.0 + math.cos(math.pi * prog))
    return torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)


# ── One epoch ─────────────────────────────────────────────────────────────────

def run_epoch(
    model:     MacroAE,
    loader:    DataLoader,
    optimiser: torch.optim.Optimizer | None,
    device:    torch.device,
    lam_grad:  float = 1.0,
    desc:      str   = "",
) -> dict[str, float]:
    training = optimiser is not None
    model.train(training)
    mse = nn.MSELoss()

    totals = {"loss": 0.0, "mse": 0.0, "grad": 0.0}
    N = 0

    pbar = _pbar(loader, desc=desc, leave=False,
                 bar_format="{l_bar}{bar:24}{r_bar}")

    with torch.set_grad_enabled(training):
        for img, latlon in pbar:
            img    = img.to(device)
            latlon = latlon.to(device)

            recon, _ = model(img, latlon)

            l_mse  = mse(recon, img)
            l_grad = gradient_loss(recon, img) if lam_grad > 0 else img.new_tensor(0.)
            loss   = l_mse + lam_grad * l_grad

            if training:
                optimiser.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimiser.step()

            B = img.size(0)
            if torch.isfinite(loss):
                totals["loss"] += loss.item() * B
                totals["mse"]  += l_mse.item() * B
                totals["grad"] += l_grad.item() * B
                N += B

            if hasattr(pbar, "set_postfix"):
                pbar.set_postfix(loss=f"{loss.item():.4f}")

    n = max(N, 1)
    return {k: v / n for k, v in totals.items()}


# ── CLI ───────────────────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="pretrain_encoder",
                                description="Self-supervised MacroEncoder pre-training.")
    p.add_argument("--benchmark-dir", type=Path,
                   default=PROJECT_ROOT / "data" / "benchmark" / "typhoon_prediction")
    p.add_argument("--ckpt-dir", type=Path,
                   default=PROJECT_ROOT / "models" / "checkpoints" / "NeST")
    p.add_argument("--log-dir",  type=Path,
                   default=PROJECT_ROOT / "logs" / "NeST")

    p.add_argument("--epochs",      type=int,   default=30)
    p.add_argument("--batch-size",  type=int,   default=64)
    p.add_argument("--lr",          type=float, default=1e-3)
    p.add_argument("--weight-decay",type=float, default=1e-4)
    p.add_argument("--lam-grad",    type=float, default=1.0)
    p.add_argument("--c-mac",       type=int,   default=32)
    p.add_argument("--save-every",  type=int,   default=10)
    p.add_argument("--num-workers", type=int,   default=8)
    p.add_argument("--device",      default="auto")
    p.add_argument("--resume",      type=Path,  default=None,
                   help="resume from a MacroAE checkpoint (full state_dict)")
    return p


# ── Main ──────────────────────────────────────────────────────────────────────

def main(argv=None) -> None:
    args   = build_parser().parse_args(argv)
    device = resolve_device(args.device)

    cfg_path = args.benchmark_dir / "config.yaml"
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)
    zarr_path = Path(cfg["processed_dir"]) / "images.zarr"
    meta_df   = pd.read_parquet(args.benchmark_dir / "train.parquet")

    ts       = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = args.log_dir / f"mae_{ts}.log"
    log      = Logger(log_path)

    log.write(f"MacroEncoder pre-training  device={device}  c_mac={args.c_mac}")
    log.write(f"Epochs={args.epochs}  bs={args.batch_size}  lr={args.lr}  lam_grad={args.lam_grad}")

    # Use same typhoon-level split as main training
    all_ids = sorted(meta_df["typhoon_id"].unique())
    rng     = np.random.default_rng(42)
    rng.shuffle(all_ids)
    n_val     = max(1, int(len(all_ids) * 0.15))
    val_ids   = all_ids[:n_val]
    train_ids = all_ids[n_val:]

    train_ds = FlatFrameDataset(meta_df, zarr_path, train_ids)
    val_ds   = FlatFrameDataset(meta_df, zarr_path, val_ids)
    log.write(f"Frames: train={len(train_ds)}  val={len(val_ds)}")

    dl_kw = dict(num_workers=args.num_workers, pin_memory=True,
                 persistent_workers=(args.num_workers > 0), prefetch_factor=2)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,  **dl_kw)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size, shuffle=False, **dl_kw)

    model = MacroAE(c_mac=args.c_mac).to(device)

    if args.resume and args.resume.exists():
        model.load_state_dict(torch.load(args.resume, map_location=device))
        log.write(f"Resumed from {args.resume}")

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log.write(f"MacroAE parameters: {n_params:,}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                            weight_decay=args.weight_decay)
    sch = make_scheduler(opt, args.epochs, max(1, args.epochs // 10))

    args.ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_path = args.ckpt_dir / "mae_best.pt"
    best_val  = math.inf
    ep_times  = []

    log.write(f"\n{'Ep':>4}  {'tr_loss':>8}  {'tr_mse':>7}  {'tr_grad':>7}"
              f"  {'va_loss':>8}  {'va_mse':>7}  {'lr':>8}  {'time':>8}  {'ETA':>9}")
    log.write("─" * 90)

    try:
        for epoch in range(1, args.epochs + 1):
            t0 = time.time()
            tr = run_epoch(model, train_loader, opt, device,
                           lam_grad=args.lam_grad,
                           desc=f"[mae] Ep{epoch} train")
            va = run_epoch(model, val_loader, None, device,
                           lam_grad=args.lam_grad,
                           desc=f"[mae] Ep{epoch} val  ")
            lr = sch.get_last_lr()[0]
            sch.step()
            ep_t = time.time() - t0
            ep_times.append(ep_t)

            improved = va["loss"] < best_val
            if improved:
                best_val = va["loss"]
                torch.save(model.state_dict(), best_path)

            if epoch % args.save_every == 0:
                torch.save(model.state_dict(),
                           args.ckpt_dir / f"mae_ep{epoch}.pt")

            recent = ep_times[-3:]
            eta    = (sum(recent) / len(recent)) * (args.epochs - epoch)
            mark   = " ✓" if improved else ""
            log.write(
                f"{epoch:>4}  {tr['loss']:>8.4f}  {tr['mse']:>7.4f}  {tr['grad']:>7.4f}"
                f"  {va['loss']:>8.4f}  {va['mse']:>7.4f}  {lr:>8.2e}"
                f"  {_fmt(ep_t):>8}  {_fmt(eta):>9}{mark}"
            )

    except KeyboardInterrupt:
        intr_path = args.ckpt_dir / "mae_interrupted.pt"
        torch.save(model.state_dict(), intr_path)
        log.write(f"\n⚠  Interrupted at epoch {epoch} — saved to {intr_path}")

    log.write(f"\nBest val loss: {best_val:.4f}  checkpoint: {best_path}")

    # Save encoder-only weights for easy loading into NeST
    enc_path = args.ckpt_dir / "mae_encoder_only.pt"
    torch.save(model.mac_encoder.state_dict(), enc_path)
    log.write(f"Encoder-only weights saved to {enc_path}")
    log.close()


if __name__ == "__main__":
    main()
