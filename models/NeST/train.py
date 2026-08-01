#!/usr/bin/env python3
"""
NeST training script.

Two training modes
------------------
  joint      (default)
    Train the full model end-to-end from the start.
    Loss = λ_img·MSE(img) + λ_ll·MSE(latlon) + λ_mac·MSE(macro)
           + λ_grad·grad_loss + λ_fft·fft_loss

  twostage
    Stage 1: train MacroEncoder alone (self-supervised macro reconstruction).
             Uses --stage1-epochs epochs with --stage1-lr.
    Stage 2: freeze encoder, train MacroTransformer + ImageDecoder + ScalarHead.
             Uses remaining epochs (--epochs - --stage1-epochs).

Checkpoint naming
-----------------
  models/checkpoints/NeST/nest_{mode}_best.pt      — best val loss
  models/checkpoints/NeST/nest_{mode}_ep{N}.pt     — periodic save every --save-every epochs

Logging
-------
  logs/NeST/nest_{mode}_{timestamp}.log   — plain-text per-epoch table

Usage
-----
  # Joint training (default)
  python models/NeST/train.py

  # Two-stage training
  python models/NeST/train.py --mode twostage --stage1-epochs 20

  # Eval only
  python models/NeST/train.py --eval-only --mode joint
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

from models.NeST.dataset import TyphoonNeST, make_splits, META_STD
from models.NeST.model   import NeST, gradient_loss, fft_magnitude_loss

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
    model:     NeST,
    loader:    DataLoader,
    optimiser: torch.optim.Optimizer | None,
    device:    torch.device,
    *,
    lam_img:   float = 1.0,
    lam_ll:    float = 1.0,
    lam_mac:   float = 0.1,
    lam_grad:  float = 1.0,
    lam_fft:   float = 0.1,
    ss_prob:   float = 0.0,
    stage:     Literal["joint", "macro_only"] = "joint",
    desc:      str   = "",
) -> dict[str, float]:
    """
    stage="macro_only" is used during stage-1 of twostage training.
    Only the macro reconstruction loss is computed; image decoder is skipped.
    """
    training = optimiser is not None
    model.train(training)
    mse = nn.MSELoss()

    totals: dict[str, float] = {
        k: 0.0 for k in ["loss", "img", "latlon", "macro", "grad", "fft"]
    }
    N = 0

    pbar = _pbar(loader, desc=desc, leave=False,
                 bar_format="{l_bar}{bar:24}{r_bar}")

    with torch.set_grad_enabled(training):
        for batch in pbar:
            imgs_in   = batch.images_in.to(device)     # (B, T_in, 1, H, W)
            meta_in   = batch.meta_in.to(device)        # (B, T_in, 4)
            imgs_tgt  = batch.images_tgt.to(device)     # (B, T_pred, 1, H, W)
            ll_tgt    = batch.meta_tgt_abs.to(device)   # (B, T_pred, 2)
            B = imgs_in.size(0)

            # Build macro ground truth from target images for scheduled sampling
            # and macro supervision: encode targets using current encoder
            with torch.no_grad():
                # Encode all T_pred target frames in one batched call
                macro_gt = model._encode_frames(
                    imgs_tgt, ll_tgt
                ).detach()   # (B, T_pred, C_mac, 64, 64)

            if stage == "macro_only":
                # Stage-1: only supervise macro reconstruction.
                # Run the full forward pass but only keep the macro loss.
                out = model(imgs_in, meta_in, macro_gt=macro_gt, ss_prob=ss_prob)
                l_mac  = mse(out["macro_pred"], macro_gt)
                loss   = l_mac
                l_img  = imgs_in.new_tensor(0.)
                l_ll   = imgs_in.new_tensor(0.)
                l_grad = imgs_in.new_tensor(0.)
                l_fft  = imgs_in.new_tensor(0.)
            else:
                # Full joint forward pass
                out = model(imgs_in, meta_in, macro_gt=macro_gt, ss_prob=ss_prob)
                pred_imgs   = out["pred_images"]   # (B, T_pred, 1, H, W)
                pred_ll     = out["pred_latlon"]   # (B, T_pred, 2)
                macro_pred  = out["macro_pred"]    # (B, T_pred, C, 64, 64)

                # Flatten time into batch for image losses
                B_T  = B * imgs_tgt.size(1)
                pi   = pred_imgs.view(B_T, 1, 256, 256)
                ti   = imgs_tgt.view(B_T, 1, 256, 256)

                l_img  = mse(pi, ti)
                l_ll   = mse(pred_ll, ll_tgt)
                l_mac  = mse(macro_pred, macro_gt)
                l_grad = gradient_loss(pi, ti)     if lam_grad > 0 else pi.new_tensor(0.)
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
                if torch.isfinite(loss) and loss.item() < 1e6:
                    optimiser.step()
                else:
                    optimiser.zero_grad()

            if torch.isfinite(loss) and loss.item() < 1e6:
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
    p = argparse.ArgumentParser(prog="nest_train",
                                description="NeST typhoon prediction training.")
    # Paths
    p.add_argument("--benchmark-dir", type=Path,
                   default=PROJECT_ROOT / "data" / "benchmark" / "typhoon_prediction")
    p.add_argument("--ckpt-dir", type=Path,
                   default=PROJECT_ROOT / "models" / "checkpoints" / "NeST")
    p.add_argument("--log-dir",  type=Path,
                   default=PROJECT_ROOT / "logs" / "NeST")

    # Training mode
    p.add_argument("--mode", choices=["joint", "twostage"], default="joint",
                   help="joint: end-to-end; twostage: encoder pre-train then full fine-tune")
    p.add_argument("--stage1-epochs", type=int, default=20,
                   help="epochs for macro-encoder pre-training (twostage only)")
    p.add_argument("--stage1-lr",     type=float, default=1e-3)

    # Training hyper-params
    p.add_argument("--epochs",     type=int,   default=60)
    p.add_argument("--batch-size", type=int,   default=16)
    p.add_argument("--lr",         type=float, default=6e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--ss-max",     type=float, default=0.5,
                   help="max scheduled-sampling probability (reached at last epoch)")

    # Loss weights
    p.add_argument("--lam-img",  type=float, default=1.0)
    p.add_argument("--lam-ll",   type=float, default=1.0,
                   help="lat/lon MSE weight")
    p.add_argument("--lam-mac",  type=float, default=0.01,
                   help="macro token reconstruction MSE weight")
    p.add_argument("--lam-grad", type=float, default=1.0)
    p.add_argument("--lam-fft",  type=float, default=0.1)

    # Model hyper-params
    p.add_argument("--c-mac",   type=int,   default=32,
                   help="macro token channels C_mac (64×64×C_mac macro token map)")
    p.add_argument("--d-cross", type=int,   default=64,
                   help="hidden dim inside DeformableCrossScaleBlock")
    p.add_argument("--n-heads", type=int,   default=4)
    p.add_argument("--n-cross", type=int,   default=4,
                   help="number of DeformableCrossScaleBlock layers per rollout step")
    p.add_argument("--K",       type=int,   default=4,
                   help="deformable sampling points per query (top-down=K, bottom-up=2K)")
    p.add_argument("--dropout", type=float, default=0.0)

    # Misc
    p.add_argument("--save-every", type=int,   default=10,
                   help="save periodic checkpoint every N epochs")
    p.add_argument("--eval-only",  action="store_true")
    p.add_argument("--device",     default="auto")
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--encoder-ckpt", type=Path, default=None,
                   help="path to encoder-only weights from pretrain_encoder.py "
                        "(mae_encoder_only.pt); loaded before training begins")
    p.add_argument("--node-encoder-ckpt", type=Path, default=None,
                   help="path to NodeEncoder weights from pretrain_node_encoder.py "
                        "(node_encoder_only.pt); loaded and frozen before training")
    return p


def _hdr_joint() -> str:
    return (f"\n{'Ep':>4}  {'tr_loss':>8}  {'tr_img':>7}  {'tr_ll':>6}  "
            f"{'tr_mac':>6}  {'tr_grad':>7}  {'tr_fft':>6}  "
            f"{'va_loss':>8}  {'va_img':>7}  {'va_ll':>6}  "
            f"{'lr':>8}  {'ss':>5}  {'time':>8}  {'ETA':>9}")


def _row_joint(ep, tr, va, lr, ss, ep_t, eta, mark) -> str:
    return (f"{ep:>4}  {tr['loss']:>8.4f}  {tr['img']:>7.4f}  {tr['latlon']:>6.4f}  "
            f"{tr['macro']:>6.4f}  {tr['grad']:>7.4f}  {tr['fft']:>6.4f}  "
            f"{va['loss']:>8.4f}  {va['img']:>7.4f}  {va['latlon']:>6.4f}  "
            f"{lr:>8.2e}  {ss:>5.2f}  {_fmt(ep_t):>8}  {_fmt(eta):>9}{mark}")


def train_loop(
    model, train_loader, val_loader, optimiser, scheduler,
    total_epochs, args, device, log, ckpt_dir, mode_tag,
    stage="joint", start_epoch=1, best_val=math.inf,
    epoch_times=None,
) -> tuple[float, list[float]]:
    """Generic training loop. Returns (best_val, epoch_times)."""
    if epoch_times is None:
        epoch_times = []

    log.write(_hdr_joint())
    log.write("─" * 130)

    try:
        for epoch in range(start_epoch, start_epoch + total_epochs):
            rel_ep  = epoch - start_epoch      # 0-based within this stage
            ss_prob = args.ss_max * rel_ep / max(1, total_epochs - 1)

            t0 = time.time()
            tr = run_epoch(model, train_loader, optimiser, device,
                           lam_img=args.lam_img, lam_ll=args.lam_ll,
                           lam_mac=args.lam_mac, lam_grad=args.lam_grad,
                           lam_fft=args.lam_fft, ss_prob=ss_prob, stage=stage,
                           desc=f"[{mode_tag}] Ep{epoch} train")
            va = run_epoch(model, val_loader, None, device,
                           lam_img=args.lam_img, lam_ll=args.lam_ll,
                           lam_mac=args.lam_mac, lam_grad=args.lam_grad,
                           lam_fft=args.lam_fft, ss_prob=0.0, stage=stage,
                           desc=f"[{mode_tag}] Ep{epoch} val  ")
            lr = scheduler.get_last_lr()[0]
            scheduler.step()
            ep_t = time.time() - t0
            epoch_times.append(ep_t)

            # Best checkpoint
            improved = va["loss"] < best_val
            if improved:
                best_val = va["loss"]
                path = ckpt_dir / f"nest_{args.mode}_best.pt"
                torch.save(model.state_dict(), path)

            # Periodic checkpoint
            if epoch % args.save_every == 0:
                path = ckpt_dir / f"nest_{args.mode}_ep{epoch}.pt"
                torch.save(model.state_dict(), path)

            recent  = epoch_times[-3:]
            eta     = (sum(recent) / len(recent)) * (total_epochs - rel_ep - 1)
            mark    = " ✓" if improved else ""
            log.write(_row_joint(epoch, tr, va, lr, ss_prob, ep_t, eta, mark))

    except KeyboardInterrupt:
        intr_path = ckpt_dir / f"nest_{args.mode}_interrupted.pt"
        torch.save(model.state_dict(), intr_path)
        log.write(f"\n⚠  Interrupted at epoch {epoch} — checkpoint saved to {intr_path}")

    return best_val, epoch_times


def main(argv=None) -> None:
    args   = build_parser().parse_args(argv)
    device = resolve_device(args.device)

    # ── Load config & data ────────────────────────────────────────────────────
    cfg_path = args.benchmark_dir / "config.yaml"
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)

    t_in      = cfg["params"]["input_frames"]    # 6
    t_pred    = cfg["params"]["predict_frames"]  # 12
    zarr_path = Path(cfg["processed_dir"]) / "images.zarr"
    meta_df   = pd.read_parquet(args.benchmark_dir / "train.parquet")

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = args.log_dir / f"nest_{args.mode}_{ts}.log"
    log = Logger(log_path)

    log.write(f"NeST — mode={args.mode}  device={device}")
    log.write(f"Benchmark : {args.benchmark_dir}")
    log.write(f"T_in={t_in}  T_pred={t_pred}  p_patch=3")

    train_ds, val_ds = make_splits(meta_df, zarr_path, t_in, t_pred)
    log.write(f"Windows: train={len(train_ds)}  val={len(val_ds)}")
    log.write(f"Zero-frames skipped in train: {train_ds._n_skipped}")

    dl_kw = dict(num_workers=args.num_workers, pin_memory=True,
                 persistent_workers=(args.num_workers > 0), prefetch_factor=2)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                              shuffle=True,  **dl_kw)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size,
                              shuffle=False, **dl_kw)

    # ── Build model ───────────────────────────────────────────────────────────
    model = NeST(
        c_mac=args.c_mac, d=args.d_cross, n_heads=args.n_heads,
        n_cross=args.n_cross, K=args.K, p_patch=3,
        t_in=t_in, t_pred=t_pred,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log.write(f"Parameters: {n_params:,}")
    log.write(f"Loss: lam_img={args.lam_img} lam_ll={args.lam_ll} "
              f"lam_mac={args.lam_mac} lam_grad={args.lam_grad} lam_fft={args.lam_fft}")

    # Load pre-trained encoder weights if provided
    if args.encoder_ckpt is not None:
        if not args.encoder_ckpt.exists():
            log.write(f"ERROR: --encoder-ckpt not found: {args.encoder_ckpt}")
            sys.exit(1)
        enc_state = torch.load(args.encoder_ckpt, map_location=device)
        model.mac_encoder.load_state_dict(enc_state)
        for p in model.mac_encoder.parameters():
            p.requires_grad = False
        log.write(f"Loaded pre-trained encoder from {args.encoder_ckpt} (frozen)")

    # Load pre-trained NodeEncoder weights if provided
    if args.node_encoder_ckpt is not None:
        if not args.node_encoder_ckpt.exists():
            log.write(f"ERROR: --node-encoder-ckpt not found: {args.node_encoder_ckpt}")
            sys.exit(1)
        node_enc_state = torch.load(args.node_encoder_ckpt, map_location=device)
        model.nest_core.node_encoder.load_state_dict(node_enc_state)
        for p in model.nest_core.node_encoder.parameters():
            p.requires_grad = False
        log.write(f"Loaded pre-trained NodeEncoder from {args.node_encoder_ckpt} (frozen)")

    args.ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_path = args.ckpt_dir / f"nest_{args.mode}_best.pt"

    # ── Eval only ─────────────────────────────────────────────────────────────
    if args.eval_only:
        if not best_path.exists():
            log.write(f"No checkpoint at {best_path}"); sys.exit(1)
        model.load_state_dict(torch.load(best_path, map_location=device))
        va = run_epoch(model, val_loader, None, device,
                       lam_img=args.lam_img, lam_ll=args.lam_ll,
                       lam_mac=args.lam_mac, lam_grad=args.lam_grad,
                       lam_fft=args.lam_fft)
        log.write(
            f"Val  loss={va['loss']:.4f}  img={va['img']:.4f}  "
            f"latlon={va['latlon']:.4f}  macro={va['macro']:.4f}"
        )
        _print_sample_errors(model, val_ds, device, log)
        log.close(); return

    # ── Training ──────────────────────────────────────────────────────────────
    t_total = time.time()

    if args.mode == "joint":
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                weight_decay=args.weight_decay)
        sch = make_scheduler(opt, args.epochs, max(1, args.epochs // 10))
        best_val, _ = train_loop(
            model, train_loader, val_loader, opt, sch,
            args.epochs, args, device, log, args.ckpt_dir,
            mode_tag="joint", stage="joint",
        )

    else:  # twostage
        s1_ep = args.stage1_epochs
        s2_ep = args.epochs - s1_ep

        # Stage 1: encoder + macro transformer only
        log.write(f"\n{'='*60}")
        log.write(f"Stage 1: macro encoder pre-training ({s1_ep} epochs)")
        log.write(f"{'='*60}")
        opt1 = torch.optim.AdamW(
            model.encoder_params() + list(model.nest_core.parameters()),
            lr=args.stage1_lr, weight_decay=args.weight_decay,
        )
        sch1 = make_scheduler(opt1, s1_ep, max(1, s1_ep // 10))
        best_val, ep_times = train_loop(
            model, train_loader, val_loader, opt1, sch1,
            s1_ep, args, device, log, args.ckpt_dir,
            mode_tag="s1", stage="macro_only", start_epoch=1,
        )
        # Save stage-1 checkpoint
        torch.save(model.state_dict(),
                   args.ckpt_dir / f"nest_twostage_stage1.pt")

        # Stage 2: freeze encoder, train everything else
        log.write(f"\n{'='*60}")
        log.write(f"Stage 2: full model fine-tuning ({s2_ep} epochs, encoder frozen)")
        log.write(f"{'='*60}")
        model.freeze_encoder()
        opt2 = torch.optim.AdamW(
            model.predictor_params(),
            lr=args.lr, weight_decay=args.weight_decay,
        )
        sch2 = make_scheduler(opt2, s2_ep, max(1, s2_ep // 10))
        best_val, _ = train_loop(
            model, train_loader, val_loader, opt2, sch2,
            s2_ep, args, device, log, args.ckpt_dir,
            mode_tag="s2", stage="joint", start_epoch=s1_ep + 1,
            best_val=best_val, epoch_times=ep_times,
        )
        model.unfreeze_encoder()

    total_t = time.time() - t_total
    log.write(f"\nBest val loss: {best_val:.4f}  checkpoint: {best_path}")
    log.write(f"Total training time: {_fmt(total_t)}")

    # Final sample evaluation
    model.load_state_dict(torch.load(best_path, map_location=device))
    _print_sample_errors(model, val_ds, device, log)
    log.close()


@torch.no_grad()
def _print_sample_errors(model: NeST, val_ds, device, log: Logger) -> None:
    model.eval()
    log.write(f"\n{'─'*55}")
    log.write(f"{'Sample':>6}  {'mean_lat_err':>13}  {'mean_lon_err':>13}")
    log.write(f"{'─'*55}")
    for i in range(min(5, len(val_ds))):
        sample = val_ds[i]
        imgs = sample.images_in.unsqueeze(0).to(device)
        meta = sample.meta_in.unsqueeze(0).to(device)
        out  = model(imgs, meta)
        pred = out["pred_latlon"].cpu().squeeze(0).numpy()   # (T_pred, 2)
        true = sample.meta_tgt_abs.numpy()                   # (T_pred, 2)
        err  = np.abs(pred - true) * META_STD[:2]
        log.write(f"  {i:>4}   {err[:,0].mean():>12.2f}°  {err[:,1].mean():>12.2f}°")
    log.write(f"{'─'*55}\n")


if __name__ == "__main__":
    main()
