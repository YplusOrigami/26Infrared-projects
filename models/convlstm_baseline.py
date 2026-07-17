#!/usr/bin/env python3
"""
ConvLSTM baseline for typhoon prediction.

Reads config from data/benchmark/typhoon_prediction/config.yaml.

Model
-----
  Encoder : stack of ConvLSTM cells that digest T_in image frames,
            conditioned at each step via FiLM on (lat, lon)
  Head A  : ConvTranspose decoder → next-frame image  (256×256)
  Head B  : MLP on final hidden state → Δ(lat, lon)
            (pressure / wind are implicit in the image)

Loss
----
  L_img   = MSE(pred_image, target_image)          (normalised BT)
  L_meta  = MSE(pred_delta, target_delta)          (normalised Δlat, Δlon)
  L_total = L_img + λ * L_meta                     (λ=10 by default)

Usage
-----
  # train
  python models/convlstm_baseline.py

  # train with custom settings
  python models/convlstm_baseline.py --epochs 50 --batch-size 8 --lr 3e-4

  # evaluate only (loads best checkpoint)
  python models/convlstm_baseline.py --eval-only
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import NamedTuple

import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader, Dataset, random_split

try:
    from tqdm import tqdm as _tqdm
    def _pbar(iterable, **kw):
        return _tqdm(iterable, **kw)
except ImportError:
    def _pbar(iterable, **kw):  # silent fallback
        return iterable


def _fmt_duration(seconds: float) -> str:
    seconds = int(seconds)
    h, rem = divmod(seconds, 3600)
    m, s   = divmod(rem, 60)
    return f"{h}h{m:02d}m{s:02d}s" if h else f"{m}m{s:02d}s"

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# ── Constants ─────────────────────────────────────────────────────────────────

BT_MEAN  = 250.0    # rough brightness-temperature mean (K)
BT_STD   = 30.0     # rough std

# scalar normalisation (roughly unit-variance over WP typhoons)
META_MEAN = np.array([20.0,  140.0, 990.0,  30.0], dtype=np.float32)  # lat, lon, P, wind
META_STD  = np.array([10.0,   20.0,  15.0,  20.0], dtype=np.float32)


# ── Dataset ───────────────────────────────────────────────────────────────────

class TyphoonWindow(NamedTuple):
    images_in:   torch.Tensor   # (T_in,  1, H, W)  normalised BT
    meta_in:     torch.Tensor   # (T_in,  4)         normalised scalars (kept for FiLM lat/lon)
    image_tgt:   torch.Tensor   # (1, H, W)
    meta_tgt:    torch.Tensor   # (4,)               next-frame absolute scalars (unnorm)
    meta_delta:  torch.Tensor   # (2,)               Δ(lat, lon) normalised only


class TyphoonSequenceDataset(Dataset):
    """
    Sliding-window dataset over per-typhoon frame sequences.

    Each sample:
      input  : T_in consecutive frames  +  metadata
      target : the frame immediately after the last input frame
    """

    def __init__(
        self,
        meta_df: pd.DataFrame,
        zarr_path: Path,
        t_in: int = 6,
        typhoon_ids: list[str] | None = None,
    ):
        import zarr
        _store = zarr.open(str(zarr_path))
        # zarr 3.x open() on an array path returns a Group; fall back to open_array
        if hasattr(_store, "oindex"):
            self.zarr = _store
        else:
            self.zarr = zarr.open_array(str(zarr_path), mode="r")
        self.t_in   = t_in
        self.windows: list[tuple[list[int], int]] = []   # (in_frame_idxs, tgt_frame_idx)

        ids = typhoon_ids if typhoon_ids is not None else meta_df["typhoon_id"].unique().tolist()
        for tid in ids:
            grp = meta_df[meta_df["typhoon_id"] == tid].sort_values("frame_idx")
            frame_idxs = grp["frame_idx"].tolist()
            if len(frame_idxs) < t_in + 1:
                continue
            for i in range(len(frame_idxs) - t_in):
                self.windows.append((frame_idxs[i : i + t_in], frame_idxs[i + t_in]))

        # Build a frame_idx → row lookup for fast scalar access
        self._meta = meta_df.set_index("frame_idx")

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, idx: int) -> TyphoonWindow:
        in_idxs, tgt_idx = self.windows[idx]

        # Images  (zarr 2: array[i, 0];  zarr 3: array.oindex[i, 0])
        def _read_frame(fi: int) -> np.ndarray:
            if hasattr(self.zarr, "oindex"):
                return np.asarray(self.zarr[fi, 0])
            return np.asarray(self.zarr.oindex[fi, 0])

        imgs_in = np.stack(
            [_read_frame(i) for i in in_idxs], axis=0
        ).astype(np.float32)                         # (T_in, H, W)
        img_tgt = _read_frame(tgt_idx).astype(np.float32)  # (H, W)

        imgs_in = (imgs_in - BT_MEAN) / BT_STD
        img_tgt = (img_tgt - BT_MEAN) / BT_STD

        # Scalars
        def _row(fi: int) -> np.ndarray:
            r = self._meta.loc[fi]
            return np.array([r["lat"], r["lon"], r["pressure"], r["wind"]], dtype=np.float32)

        meta_in  = np.stack([_row(i) for i in in_idxs], axis=0)   # (T_in, 4)
        meta_tgt_abs = _row(tgt_idx)                                # (4,)

        # Only track Δ(lat, lon); pressure/wind are implicit in the image
        meta_delta_norm = (meta_tgt_abs[:2] - meta_in[-1, :2]) / META_STD[:2]
        meta_in_norm    = (meta_in - META_MEAN) / META_STD

        return TyphoonWindow(
            images_in  = torch.from_numpy(imgs_in[:, None, :, :]),   # (T, 1, H, W)
            meta_in    = torch.from_numpy(meta_in_norm),
            image_tgt  = torch.from_numpy(img_tgt[None]),            # (1, H, W)
            meta_tgt   = torch.from_numpy(meta_tgt_abs),
            meta_delta = torch.from_numpy(meta_delta_norm),
        )


# ── ConvLSTM cell ─────────────────────────────────────────────────────────────

class ConvLSTMCell(nn.Module):
    def __init__(self, in_ch: int, hidden_ch: int, kernel: int = 3):
        super().__init__()
        pad = kernel // 2
        self.hidden_ch = hidden_ch
        self.gates = nn.Conv2d(in_ch + hidden_ch, 4 * hidden_ch, kernel, padding=pad)

    def forward(
        self,
        x: torch.Tensor,
        state: tuple[torch.Tensor, torch.Tensor] | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, _, H, W = x.shape
        if state is None:
            h = x.new_zeros(B, self.hidden_ch, H, W)
            c = x.new_zeros(B, self.hidden_ch, H, W)
        else:
            h, c = state
        gates = self.gates(torch.cat([x, h], dim=1))
        i, f, g, o = gates.chunk(4, dim=1)
        i, f, o = torch.sigmoid(i), torch.sigmoid(f), torch.sigmoid(o)
        g = torch.tanh(g)
        c = f * c + i * g
        h = o * torch.tanh(c)
        return h, c


# ── FiLM conditioning ──────────────────────────────────────────────────────────

class MetaFiLM(nn.Module):
    """
    Feature-wise Linear Modulation conditioned on (lat, lon).

    Predicts per-channel scale γ and shift β from normalised geographic
    coordinates so the model knows where in the world the typhoon is.

    Input:  (B, 2)  — normalised (lat, lon)
    Output: γ (B, hidden_ch, 1, 1), β (B, hidden_ch, 1, 1)
    Applied as  h = γ · h + β  after each ConvLSTM step.
    """

    def __init__(self, hidden_ch: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, hidden_ch), nn.SiLU(),
            nn.Linear(hidden_ch, 2 * hidden_ch),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, latlon: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.net(latlon)                    # (B, 2*hidden_ch)
        gamma, beta = out.chunk(2, dim=-1)        # each (B, hidden_ch)
        gamma = (1.0 + gamma).unsqueeze(-1).unsqueeze(-1)  # (B, C, 1, 1)
        beta  = beta.unsqueeze(-1).unsqueeze(-1)
        return gamma, beta


# ── Full model ────────────────────────────────────────────────────────────────

class TyphoonConvLSTM(nn.Module):
    """
    Architecture
    ────────────
    Spatial encoder (shared across time):
      Conv 1→16 → Conv 16→32  (stride-2 each: 256→64)

    ConvLSTM stack (temporal), FiLM-conditioned on (lat, lon) each step:
      Cell-1: 32 → 64  → FiLM(lat, lon)
      Cell-2: 64 → 64  → FiLM(lat, lon)

    Image decoder (from final hidden state h2):
      ConvTranspose ×2 (64→32→1, back to 256×256)

    Scalar head (from gap-pooled h2):
      MLP 64 → 64 → 2  (predicts normalised Δlat, Δlon only;
      pressure/wind are implicit in the image)
    """

    def __init__(self, img_hw: tuple[int, int] = (256, 256)):
        super().__init__()

        # Spatial encoder (applied to each timestep independently)
        self.enc = nn.Sequential(
            nn.Conv2d(1,  16, 3, stride=2, padding=1),  nn.ReLU(),   # →128
            nn.Conv2d(16, 32, 3, stride=2, padding=1),  nn.ReLU(),   # →64
        )

        # ConvLSTM stack
        self.clstm1 = ConvLSTMCell(32, 64)
        self.clstm2 = ConvLSTMCell(64, 64)

        # FiLM modules for each cell
        self.film1 = MetaFiLM(64)
        self.film2 = MetaFiLM(64)

        # Image decoder
        self.dec = nn.Sequential(
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1),  nn.ReLU(),  # →128
            nn.ConvTranspose2d(32, 16, 4, stride=2, padding=1),  nn.ReLU(),  # →256
            nn.Conv2d(16, 1, 3, padding=1),
        )

        # Scalar head: gap(h2) → Δ(lat, lon)
        self.scalar_head = nn.Sequential(
            nn.Linear(64, 64), nn.ReLU(),
            nn.Linear(64, 2),
        )

    def forward(
        self,
        images_in: torch.Tensor,   # (B, T, 1, H, W)
        meta_in:   torch.Tensor,   # (B, T, 4)  full meta; only lat/lon used for FiLM
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, C, H, W = images_in.shape

        s1 = s2 = None
        for t in range(T):
            latlon = meta_in[:, t, :2]                # (B, 2) normalised lat/lon

            feat = self.enc(images_in[:, t])          # (B, 32, H/4, W/4)
            h1, c1 = self.clstm1(feat, s1)
            g1, b1 = self.film1(latlon)
            h1 = g1 * h1 + b1
            s1 = (h1, c1)

            h2, c2 = self.clstm2(h1, s2)
            g2, b2 = self.film2(latlon)
            h2 = g2 * h2 + b2
            s2 = (h2, c2)

        pred_img   = self.dec(h2)                     # (B, 1, H, W)
        gap        = h2.mean(dim=(-2, -1))            # (B, 64)
        pred_delta = self.scalar_head(gap)            # (B, 2)  Δ(lat, lon)

        return pred_img, pred_delta


# ── Training helpers ──────────────────────────────────────────────────────────

def make_splits(
    meta_df: pd.DataFrame,
    zarr_path: Path,
    t_in: int,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[TyphoonSequenceDataset, TyphoonSequenceDataset]:
    """
    Since the current zarr only covers 1978-1981 (all in train years),
    split by typhoon ID: 85% train, 15% val.
    """
    all_ids = sorted(meta_df["typhoon_id"].unique())
    rng = np.random.default_rng(seed)
    rng.shuffle(all_ids)
    n_val = max(1, int(len(all_ids) * val_ratio))
    val_ids  = all_ids[:n_val]
    train_ids = all_ids[n_val:]

    train_ds = TyphoonSequenceDataset(meta_df, zarr_path, t_in, train_ids)
    val_ds   = TyphoonSequenceDataset(meta_df, zarr_path, t_in, val_ids)
    return train_ds, val_ds


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimiser: torch.optim.Optimizer | None,
    device: torch.device,
    lam: float,
    desc: str = "",
) -> dict[str, float]:
    training = optimiser is not None
    model.train(training)
    tot = img_tot = meta_tot = 0.0
    mse = nn.MSELoss()

    pbar = _pbar(loader, desc=desc, leave=False,
                 bar_format="{l_bar}{bar:24}{r_bar}")
    with torch.set_grad_enabled(training):
        for batch in pbar:
            imgs_in    = batch.images_in.to(device)
            meta_in    = batch.meta_in.to(device)
            img_tgt    = batch.image_tgt.to(device)
            meta_delta = batch.meta_delta.to(device)

            pred_img, pred_delta = model(imgs_in, meta_in)

            l_img  = mse(pred_img, img_tgt)
            l_meta = mse(pred_delta, meta_delta)
            loss   = l_img + lam * l_meta

            if training:
                optimiser.zero_grad()
                loss.backward()
                grad_norm = nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                # Skip update if loss has exploded (protects weights from corruption)
                if not (torch.isfinite(loss) and loss.item() < 1e6):
                    optimiser.zero_grad()
                else:
                    optimiser.step()

            B = imgs_in.size(0)
            # Only accumulate non-exploded losses to keep epoch stats meaningful
            if torch.isfinite(loss) and loss.item() < 1e6:
                tot      += loss.item()   * B
                img_tot  += l_img.item()  * B
                meta_tot += l_meta.item() * B

            if hasattr(pbar, "set_postfix"):
                pbar.set_postfix(loss=f"{loss.item():.4f}")

    N = len(loader.dataset)
    return {"loss": tot/N, "img": img_tot/N, "meta": meta_tot/N}


@torch.no_grad()
def evaluate_samples(
    model: nn.Module,
    val_ds: TyphoonSequenceDataset,
    device: torch.device,
    n: int = 5,
) -> None:
    """Print per-sample scalar error for the first n validation windows."""
    model.eval()
    print(f"\n{'':─<50}")
    print(f"{'Sample':>6}  {'Δlat err':>10}  {'Δlon err':>10}")
    print(f"{'':─<50}")
    for i in range(min(n, len(val_ds))):
        w = val_ds[i]
        imgs = w.images_in.unsqueeze(0).to(device)
        meta = w.meta_in.unsqueeze(0).to(device)
        _, pred_delta = model(imgs, meta)
        pred_delta = pred_delta.cpu().squeeze(0).numpy()
        true_delta = w.meta_delta.numpy()
        err = np.abs(pred_delta - true_delta) * META_STD[:2]
        print(f"  {i:>4}   {err[0]:>9.2f}°  {err[1]:>9.2f}°")
    print(f"{'':─<50}\n")


# ── CLI ───────────────────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="convlstm_baseline",
        description="ConvLSTM typhoon prediction baseline.",
    )
    p.add_argument("--benchmark-dir", type=Path,
                   default=PROJECT_ROOT / "data" / "benchmark" / "typhoon_prediction")
    p.add_argument("--epochs",     type=int,   default=30)
    p.add_argument("--batch-size", type=int,   default=4)
    p.add_argument("--lr",         type=float, default=1e-3)
    p.add_argument("--lam",        type=float, default=10.0,
                   help="Weight for scalar loss relative to image MSE.")
    p.add_argument("--ckpt-dir",   type=Path,
                   default=PROJECT_ROOT / "models" / "checkpoints")
    p.add_argument("--eval-only",  action="store_true")
    p.add_argument("--device",     default="auto",
                   help="'auto', 'cpu', 'cuda', or 'mps'")
    return p


def resolve_device(arg: str) -> torch.device:
    if arg == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(arg)


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    device = resolve_device(args.device)
    print(f"Device: {device}")

    # ── Load config + data ────────────────────────────────────────────────
    cfg_path = args.benchmark_dir / "config.yaml"
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)

    t_in = cfg["params"]["input_frames"]         # 6
    zarr_path = Path(cfg["processed_dir"]) / "images.zarr"

    print(f"Benchmark : {args.benchmark_dir}")
    print(f"T_in      : {t_in} frames")
    print(f"Zarr      : {zarr_path}")

    meta_df = pd.read_parquet(args.benchmark_dir / "train.parquet")
    print(f"Metadata  : {len(meta_df)} rows, {meta_df['typhoon_id'].nunique()} typhoons")

    train_ds, val_ds = make_splits(meta_df, zarr_path, t_in)
    print(f"Windows   : train={len(train_ds)}  val={len(val_ds)}")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                              shuffle=True,  num_workers=8, pin_memory=True,
                              persistent_workers=True, prefetch_factor=2)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size,
                              shuffle=False, num_workers=4, pin_memory=True,
                              persistent_workers=True, prefetch_factor=2)

    # ── Model ──────────────────────────────────────────────────────────────
    model = TyphoonConvLSTM(img_hw=(256, 256)).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Parameters: {n_params:,}")

    ckpt_dir = args.ckpt_dir
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / "convlstm_best.pt"

    # ── Eval-only ──────────────────────────────────────────────────────────
    if args.eval_only:
        if not ckpt_path.exists():
            print(f"No checkpoint at {ckpt_path}")
            sys.exit(1)
        model.load_state_dict(torch.load(ckpt_path, map_location=device))
        metrics = run_epoch(model, val_loader, None, device, args.lam)
        print(f"Val  loss={metrics['loss']:.4f}  img={metrics['img']:.4f}  meta={metrics['meta']:.4f}")
        evaluate_samples(model, val_ds, device)
        return

    # ── Train ──────────────────────────────────────────────────────────────
    optimiser = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=args.epochs)

    best_val_loss = math.inf
    hdr = (f"\n{'Epoch':>5}  {'train_loss':>10}  {'train_img':>10}  {'train_meta':>11}  "
           f"{'val_loss':>9}  {'val_img':>8}  {'val_meta':>9}  {'ep_time':>8}  {'ETA':>9}")
    print(hdr)
    print("─" * 96)

    epoch_times: list[float] = []
    t_train_start = time.time()

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        tr = run_epoch(model, train_loader, optimiser, device, args.lam,
                       desc=f"Ep {epoch}/{args.epochs} train")
        va = run_epoch(model, val_loader,   None,      device, args.lam,
                       desc=f"Ep {epoch}/{args.epochs} val  ")
        scheduler.step()
        ep_secs = time.time() - t0
        epoch_times.append(ep_secs)

        improved = va["loss"] < best_val_loss
        if improved:
            best_val_loss = va["loss"]
            torch.save(model.state_dict(), ckpt_path)

        # ETA based on mean of last 3 epochs
        recent = epoch_times[-3:]
        eta_secs = (sum(recent) / len(recent)) * (args.epochs - epoch)

        mark = " ✓" if improved else ""
        print(f"{epoch:>5}  {tr['loss']:>10.4f}  {tr['img']:>10.4f}  {tr['meta']:>11.4f}  "
              f"{va['loss']:>9.4f}  {va['img']:>8.4f}  {va['meta']:>9.4f}  "
              f"{_fmt_duration(ep_secs):>8}  {_fmt_duration(eta_secs):>9}{mark}")

    total_secs = time.time() - t_train_start
    print(f"\nBest val loss: {best_val_loss:.4f}  (checkpoint: {ckpt_path})")
    print(f"Total training time: {_fmt_duration(total_secs)}")

    # Final sample-level error report
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    evaluate_samples(model, val_ds, device)


if __name__ == "__main__":
    main()
