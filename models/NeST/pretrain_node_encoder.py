#!/usr/bin/env python3
"""
Masked-reconstruction pre-training for NodeEncoder.

Pipeline
--------
  1. Divide 256×256 image into P×P patches (default P=16 → 16×16 = 256 patches).
  2. Randomly mask mask_ratio of patches (default 0.75).
  3. NodeEncoder encodes the masked image (masked patches set to 0).
  4. Lightweight NodeDecoder reconstructs only the masked patches.
  5. Loss = MSE on masked pixels only + lam_grad * gradient_loss on masked region.

After training, save only the NodeEncoder weights (node_encoder_only.pt).
Load into NeST via --node-encoder-ckpt.

Usage
-----
  python models/NeST/pretrain_node_encoder.py
  python models/NeST/pretrain_node_encoder.py \\
      --epochs 30 --batch-size 32 --mask-ratio 0.75 --patch-size 16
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
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from models.NeST.dataset import BT_MEAN, BT_STD, LAT_MEAN, LAT_STD, LON_MEAN, LON_STD
from models.NeST.model import NodeEncoder, gradient_loss

try:
    from tqdm import tqdm as _tqdm
    def _pbar(it, **kw): return _tqdm(it, **kw)
except ImportError:
    def _pbar(it, **kw): return it


# ── NodeDecoder ───────────────────────────────────────────────────────────────

class NodeDecoder(nn.Module):
    """
    Lightweight decoder: (B, d, 256, 256) → (B, 1, 256, 256).
    Mirrors NodeEncoder (3 stride-1 convs), no upsampling needed.
    Only used during pre-training.
    """

    def __init__(self, d: int = 64):
        super().__init__()
        c_mid = max(d // 2, 32)
        self.net = nn.Sequential(
            nn.Conv2d(d,     c_mid, 3, padding=1),
            nn.GroupNorm(min(8, c_mid), c_mid),
            nn.GELU(),
            nn.Conv2d(c_mid, c_mid, 3, padding=1),
            nn.GroupNorm(min(8, c_mid), c_mid),
            nn.GELU(),
            nn.Conv2d(c_mid, 1,     3, padding=1),
        )
        for m in self.net:
            if isinstance(m, nn.Conv2d):
                nn.init.trunc_normal_(m.weight, std=0.02)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)   # (B, 1, 256, 256)


class NodeMAE(nn.Module):
    """NodeEncoder + NodeDecoder autoencoder wrapper for masked pre-training."""

    def __init__(self, d: int = 64):
        super().__init__()
        self.encoder = NodeEncoder(d=d)
        self.decoder = NodeDecoder(d=d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 1, 256, 256) — already masked
        return self.decoder(self.encoder(x))   # (B, 1, 256, 256)


# ── Dataset ───────────────────────────────────────────────────────────────────

class FlatFrameDataset(Dataset):
    """Single-frame dataset — same structure as pretrain_encoder.py."""

    def __init__(self, meta_df: pd.DataFrame, zarr_path: Path,
                 typhoon_ids: list[str] | None = None):
        import zarr as _zarr
        self.zarr = _zarr.open(str(zarr_path))
        ids = typhoon_ids if typhoon_ids is not None \
              else meta_df["typhoon_id"].unique().tolist()
        sub = meta_df[meta_df["typhoon_id"].isin(ids)]
        self.frame_idx = sub["frame_idx"].tolist()

    def __len__(self) -> int:
        return len(self.frame_idx)

    def __getitem__(self, i: int):
        fi  = self.frame_idx[i]
        raw = np.asarray(self.zarr[fi, 0], dtype=np.float32)
        img = torch.from_numpy((raw[None] - BT_MEAN) / BT_STD)   # (1, 256, 256)
        return img


# ── Masking ───────────────────────────────────────────────────────────────────

def make_mask(B: int, H: int, W: int, patch_size: int, mask_ratio: float,
              device: torch.device) -> torch.Tensor:
    """
    Returns a boolean mask of shape (B, 1, H, W).
    True = masked (zeroed out), False = visible.
    Patches are of size patch_size × patch_size.
    """
    assert H % patch_size == 0 and W % patch_size == 0
    n_h = H // patch_size
    n_w = W // patch_size
    n_patches = n_h * n_w
    n_masked  = int(n_patches * mask_ratio)

    # Random shuffle per sample
    noise = torch.rand(B, n_patches, device=device)
    ids   = noise.argsort(dim=1)                         # (B, n_patches)
    mask_patches = ids < n_masked                        # (B, n_patches) bool

    # Reshape to pixel mask
    mask = mask_patches.reshape(B, n_h, n_w)
    mask = mask.unsqueeze(1)                             # (B, 1, n_h, n_w)
    mask = mask.float()
    # Upsample to full resolution
    mask = F.interpolate(mask, scale_factor=patch_size, mode="nearest")  # (B,1,H,W)
    return mask.bool()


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
    model:      NodeMAE,
    loader:     DataLoader,
    optimiser:  torch.optim.Optimizer | None,
    device:     torch.device,
    patch_size: int   = 16,
    mask_ratio: float = 0.75,
    lam_grad:   float = 1.0,
    desc:       str   = "",
) -> dict[str, float]:
    training = optimiser is not None
    model.train(training)

    totals = {"loss": 0.0, "mse": 0.0, "grad": 0.0}
    N = 0
    n_batches     = len(loader)
    warmup_batches = int(n_batches * 0.8) if training else 0

    pbar = _pbar(loader, desc=desc, leave=False,
                 bar_format="{l_bar}{bar:24}{r_bar}")

    with torch.set_grad_enabled(training):
        for batch_idx, img in enumerate(pbar):
            img = img.to(device)   # (B, 1, 256, 256)
            B, _, H, W = img.shape

            # Build mask and apply to input
            mask   = make_mask(B, H, W, patch_size, mask_ratio, device)
            masked = img.clone()
            masked[mask] = 0.0     # zero out masked patches

            recon = model(masked)  # (B, 1, 256, 256)

            # Loss only on masked pixels
            diff    = recon - img
            l_mse   = (diff ** 2 * mask).sum() / mask.sum().clamp(min=1)
            l_grad  = gradient_loss(recon * mask, img * mask) if lam_grad > 0 \
                      else img.new_tensor(0.)
            loss    = l_mse + lam_grad * l_grad

            if training:
                optimiser.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimiser.step()

            if torch.isfinite(loss) and batch_idx >= warmup_batches:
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
    p = argparse.ArgumentParser(prog="pretrain_node_encoder",
                                description="Masked-reconstruction NodeEncoder pre-training.")
    p.add_argument("--benchmark-dir", type=Path,
                   default=PROJECT_ROOT / "data" / "benchmark" / "typhoon_prediction")
    p.add_argument("--ckpt-dir", type=Path,
                   default=PROJECT_ROOT / "models" / "checkpoints" / "NeST")
    p.add_argument("--log-dir",  type=Path,
                   default=PROJECT_ROOT / "logs" / "NeST")

    p.add_argument("--epochs",      type=int,   default=30)
    p.add_argument("--batch-size",  type=int,   default=32)
    p.add_argument("--lr",          type=float, default=1e-3)
    p.add_argument("--weight-decay",type=float, default=1e-4)
    p.add_argument("--lam-grad",    type=float, default=1.0)
    p.add_argument("--d",           type=int,   default=64,
                   help="NodeEncoder output channels (must match NeST --d-cross)")
    p.add_argument("--patch-size",  type=int,   default=16,
                   help="mask patch size in pixels (256/patch-size must be integer)")
    p.add_argument("--mask-ratio",  type=float, default=0.75,
                   help="fraction of patches to mask")
    p.add_argument("--save-every",  type=int,   default=10)
    p.add_argument("--num-workers", type=int,   default=8)
    p.add_argument("--device",      default="auto")
    p.add_argument("--resume",      type=Path,  default=None,
                   help="resume from node_mae_best.pt")
    return p


# ── Main ──────────────────────────────────────────────────────────────────────

def main(argv=None):
    args   = build_parser().parse_args(argv)
    device = resolve_device(args.device)

    # ── Data ─────────────────────────────────────────────────────────────────
    cfg_path = args.benchmark_dir / "config.yaml"
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)
    processed_dir = Path(cfg["processed_dir"])
    zarr_path     = processed_dir / "images.zarr"

    meta_df = pd.read_parquet(processed_dir / "metadata.parquet")
    bench_df = pd.read_parquet(args.benchmark_dir / "train.parquet")
    valid_ids = bench_df["typhoon_id"].unique()
    meta_df = meta_df[meta_df["typhoon_id"].isin(valid_ids)].copy()

    all_ids = sorted(meta_df["typhoon_id"].unique())
    rng = np.random.default_rng(42)
    rng.shuffle(all_ids)
    n_val   = max(1, int(len(all_ids) * 0.15))
    val_ids = all_ids[:n_val]
    trn_ids = all_ids[n_val:]

    train_ds = FlatFrameDataset(meta_df, zarr_path, typhoon_ids=trn_ids)
    val_ds   = FlatFrameDataset(meta_df, zarr_path, typhoon_ids=val_ids)

    dl_kw = dict(num_workers=args.num_workers, pin_memory=True,
                 persistent_workers=(args.num_workers > 0),
                 prefetch_factor=2 if args.num_workers > 0 else None)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                              shuffle=True, drop_last=True, **dl_kw)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size,
                              shuffle=False, **dl_kw)

    # ── Model ─────────────────────────────────────────────────────────────────
    model = NodeMAE(d=args.d).to(device)
    if args.resume is not None and args.resume.exists():
        model.load_state_dict(torch.load(args.resume, map_location=device))
        print(f"Resumed from {args.resume}")

    n_params = sum(p.numel() for p in model.parameters())

    # ── Logging ───────────────────────────────────────────────────────────────
    ts  = datetime.now().strftime("%Y%m%d_%H%M%S")
    log = Logger(args.log_dir / f"node_mae_{ts}.log")
    log.write(f"NodeEncoder masked pre-training  device={device}  params={n_params:,}")
    log.write(f"d={args.d}  patch_size={args.patch_size}  mask_ratio={args.mask_ratio}")
    log.write(f"train={len(train_ds):,}  val={len(val_ds):,}  "
              f"batch={args.batch_size}  lr={args.lr}")
    log.write("")

    opt   = torch.optim.AdamW(model.parameters(), lr=args.lr,
                               weight_decay=args.weight_decay)
    sched = make_scheduler(opt, args.epochs, warmup_epochs=5)

    ckpt_dir = args.ckpt_dir
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    best_val = float("inf")
    hdr = (f"{'ep':>4}  {'tr_loss':>8}  {'tr_mse':>7}  "
           f"{'va_loss':>8}  {'va_mse':>7}  {'lr':>8}  {'eta':>10}")
    log.write(hdr)
    log.write("─" * len(hdr))

    t0 = time.time()

    for ep in range(1, args.epochs + 1):
        tr_m = run_epoch(model, train_loader, opt, device,
                         patch_size=args.patch_size, mask_ratio=args.mask_ratio,
                         lam_grad=args.lam_grad, desc=f"train ep{ep}")
        va_m = run_epoch(model, val_loader, None, device,
                         patch_size=args.patch_size, mask_ratio=args.mask_ratio,
                         lam_grad=args.lam_grad, desc=f"val ep{ep}")
        sched.step()

        lr_cur  = sched.get_last_lr()[0]
        elapsed = time.time() - t0
        eta     = elapsed / ep * (args.epochs - ep)

        improved = va_m["loss"] < best_val
        if improved:
            best_val = va_m["loss"]
            torch.save(model.state_dict(), ckpt_dir / "node_mae_best.pt")
            torch.save(model.encoder.state_dict(),
                       ckpt_dir / "node_encoder_only.pt")

        mark = " ✓" if improved else ""
        line = (f"{ep:4d}  {tr_m['loss']:8.4f}  {tr_m['mse']:7.4f}  "
                f"{va_m['loss']:8.4f}  {va_m['mse']:7.4f}  "
                f"{lr_cur:.2e}  {_fmt(eta):>10}{mark}")
        log.write(line)

        if ep % args.save_every == 0:
            torch.save(model.state_dict(), ckpt_dir / f"node_mae_ep{ep}.pt")

    log.write(f"\nDone. Best val_loss={best_val:.4f}")
    log.write(f"Encoder weights: {ckpt_dir / 'node_encoder_only.pt'}")
    log.close()


if __name__ == "__main__":
    main()
