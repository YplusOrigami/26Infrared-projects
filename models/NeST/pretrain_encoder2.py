#!/usr/bin/env python3
"""
Self-supervised pre-training for MacroEncoder2 via latent reconstruction.

Mirrors pretrain_encoder.py exactly, with two differences:
  - Input: encoded.zarr  (64×64 latent features)  instead of images.zarr (256×256 images)
  - Model: MacroAE2      (64→16→64)               instead of MacroAE    (256→64→256)
  - No lat/lon conditioning needed (already baked into the pre-encoded features)

Loss:
  L = MSE(recon, feat) + lam_grad * latent_gradient_loss(recon, feat)

Saves:
  macro_ae2_best.pt       — full AE state_dict (encoder + decoder)
  macro_enc2_only.pt      — encoder-only weights for --encoder2-ckpt

Usage
-----
  python models/NeST/pretrain_encoder2.py
  python models/NeST/pretrain_encoder2.py --epochs 30 --batch-size 256 --c-mac2 32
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

from models.NeST.model_lite import MacroAE2, latent_gradient_loss

try:
    from tqdm import tqdm as _tqdm
    def _pbar(it, **kw): return _tqdm(it, **kw)
except ImportError:
    def _pbar(it, **kw): return it


# ── Flat latent dataset (single frames, no sliding window) ────────────────────

class FlatLatentDataset(Dataset):
    """One sample = one pre-encoded latent frame (C, 64, 64)."""

    def __init__(self, meta_df: pd.DataFrame, encoded_zarr_path: Path,
                 typhoon_ids: list[str] | None = None):
        import zarr as _zarr
        self.zarr = _zarr.open(str(encoded_zarr_path))
        ids = typhoon_ids if typhoon_ids is not None \
              else meta_df["typhoon_id"].unique().tolist()
        sub = meta_df[meta_df["typhoon_id"].isin(ids)]
        self.frame_idx = sub["frame_idx"].tolist()

    def __len__(self) -> int:
        return len(self.frame_idx)

    def __getitem__(self, i: int) -> torch.Tensor:
        fi   = self.frame_idx[i]
        feat = np.asarray(self.zarr[fi], dtype=np.float32)   # (C, 64, 64)
        return torch.from_numpy(feat)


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
    model:     MacroAE2,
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
        for feat in pbar:
            feat = feat.to(device)                              # (B, C, 64, 64)

            recon, _ = model(feat)                              # (B, C, 64, 64)

            l_mse  = mse(recon, feat)
            l_grad = latent_gradient_loss(recon, feat) if lam_grad > 0 \
                     else feat.new_tensor(0.)
            loss   = l_mse + lam_grad * l_grad

            if training:
                optimiser.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimiser.step()

            B = feat.size(0)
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
    p = argparse.ArgumentParser(prog="pretrain_encoder2",
                                description="Self-supervised MacroEncoder2 pre-training.")
    p.add_argument("--benchmark-dir", type=Path,
                   default=PROJECT_ROOT / "data" / "benchmark" / "typhoon_prediction")
    p.add_argument("--encoded-zarr", type=Path,
                   default=PROJECT_ROOT / "data" / "processed" / "digital_typhoon" / "encoded.zarr")
    p.add_argument("--ckpt-dir", type=Path,
                   default=PROJECT_ROOT / "models" / "checkpoints" / "NeST")
    p.add_argument("--log-dir",  type=Path,
                   default=PROJECT_ROOT / "logs" / "NeST")
    p.add_argument("--epochs",      type=int,   default=30)
    p.add_argument("--batch-size",  type=int,   default=256)
    p.add_argument("--lr",          type=float, default=1e-3)
    p.add_argument("--weight-decay",type=float, default=1e-4)
    p.add_argument("--lam-grad",    type=float, default=1.0)
    p.add_argument("--c-in",        type=int,   default=32)
    p.add_argument("--c-mac2",      type=int,   default=32)
    p.add_argument("--save-every",  type=int,   default=10)
    p.add_argument("--num-workers", type=int,   default=8)
    p.add_argument("--device",      default="auto")
    p.add_argument("--resume",      type=Path,  default=None,
                   help="resume from a MacroAE2 checkpoint (full state_dict)")
    return p


# ── Main ──────────────────────────────────────────────────────────────────────

def main(argv=None) -> None:
    args   = build_parser().parse_args(argv)
    device = resolve_device(args.device)

    cfg_path = args.benchmark_dir / "config.yaml"
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)
    meta_df = pd.read_parquet(args.benchmark_dir / "train.parquet")

    ts       = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = args.log_dir / f"enc2_{ts}.log"
    log      = Logger(log_path)

    log.write(f"MacroEncoder2 pre-training  device={device}  c_mac2={args.c_mac2}")
    log.write(f"Epochs={args.epochs}  bs={args.batch_size}  lr={args.lr}  lam_grad={args.lam_grad}")
    log.write(f"encoded_zarr={args.encoded_zarr}")

    # Same typhoon-level split as main training
    all_ids = sorted(meta_df["typhoon_id"].unique())
    rng     = np.random.default_rng(42)
    rng.shuffle(all_ids)
    n_val     = max(1, int(len(all_ids) * 0.15))
    val_ids   = all_ids[:n_val]
    train_ids = all_ids[n_val:]

    train_ds = FlatLatentDataset(meta_df, args.encoded_zarr, train_ids)
    val_ds   = FlatLatentDataset(meta_df, args.encoded_zarr, val_ids)
    log.write(f"Frames: train={len(train_ds)}  val={len(val_ds)}")

    dl_kw = dict(num_workers=args.num_workers, pin_memory=True,
                 persistent_workers=(args.num_workers > 0),
                 prefetch_factor=2 if args.num_workers > 0 else None)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,  **dl_kw)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size, shuffle=False, **dl_kw)

    model = MacroAE2(c_in=args.c_in, c_mac2=args.c_mac2).to(device)

    if args.resume and args.resume.exists():
        model.load_state_dict(torch.load(args.resume, map_location=device))
        log.write(f"Resumed from {args.resume}")

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log.write(f"MacroAE2 parameters: {n_params:,}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                            weight_decay=args.weight_decay)
    sch = make_scheduler(opt, args.epochs, max(1, args.epochs // 10))

    args.ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_path = args.ckpt_dir / "macro_ae2_best.pt"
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
                           desc=f"[enc2] Ep{epoch} train")
            va = run_epoch(model, val_loader, None, device,
                           lam_grad=args.lam_grad,
                           desc=f"[enc2] Ep{epoch} val  ")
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
                           args.ckpt_dir / f"macro_ae2_ep{epoch}.pt")

            recent = ep_times[-3:]
            eta    = (sum(recent) / len(recent)) * (args.epochs - epoch)
            mark   = " ✓" if improved else ""
            log.write(
                f"{epoch:>4}  {tr['loss']:>8.4f}  {tr['mse']:>7.4f}  {tr['grad']:>7.4f}"
                f"  {va['loss']:>8.4f}  {va['mse']:>7.4f}  {lr:>8.2e}"
                f"  {_fmt(ep_t):>8}  {_fmt(eta):>9}{mark}"
            )

    except KeyboardInterrupt:
        intr_path = args.ckpt_dir / "macro_ae2_interrupted.pt"
        torch.save(model.state_dict(), intr_path)
        log.write(f"\n⚠  Interrupted at epoch {epoch} — saved to {intr_path}")

    log.write(f"\nBest val loss: {best_val:.4f}  checkpoint: {best_path}")

    # Save encoder-only weights for --encoder2-ckpt in train_lite.py
    enc_path = args.ckpt_dir / "macro_enc2_only.pt"
    torch.save(model.encoder.state_dict(), enc_path)
    log.write(f"Encoder-only weights saved to {enc_path}")
    log.close()


if __name__ == "__main__":
    main()
