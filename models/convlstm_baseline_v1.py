#!/usr/bin/env python3
"""
ConvLSTM baseline — v1 (exposure-bias fixes)

Changes vs convlstm_baseline.py
---------------------------------
1. Scheduled Sampling
   Training randomly replaces input frames with model predictions, at a
   probability that rises linearly from 0 to --ss-max over training epochs.

2. Absolute lat/lon prediction
   The scalar head predicts absolute normalised (lat, lon) of the next frame
   instead of Δ(lat, lon).  Inference simply reads the predicted value directly
   — no cumulative addition, so positional errors do not compound.

Usage
-----
  python models/convlstm_baseline_v1.py
  python models/convlstm_baseline_v1.py --epochs 50 --ss-max 0.5
  python models/convlstm_baseline_v1.py --eval-only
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
from torch.utils.data import DataLoader, Dataset

try:
    from tqdm import tqdm as _tqdm
    def _pbar(iterable, **kw):
        return _tqdm(iterable, **kw)
except ImportError:
    def _pbar(iterable, **kw):
        return iterable


def _fmt_duration(seconds: float) -> str:
    seconds = int(seconds)
    h, rem = divmod(seconds, 3600)
    m, s   = divmod(rem, 60)
    return f"{h}h{m:02d}m{s:02d}s" if h else f"{m}m{s:02d}s"

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

BT_MEAN   = 250.0
BT_STD    = 30.0
META_MEAN = np.array([20.0, 140.0, 990.0,  30.0], dtype=np.float32)
META_STD  = np.array([10.0,  20.0,  15.0,  20.0], dtype=np.float32)


# ── Dataset ───────────────────────────────────────────────────────────────────

class TyphoonWindow(NamedTuple):
    images_in:    torch.Tensor   # (T_in, 1, H, W)
    meta_in:      torch.Tensor   # (T_in, 4)  normalised
    image_tgt:    torch.Tensor   # (1, H, W)
    meta_tgt_abs: torch.Tensor   # (2,)  absolute normalised (lat, lon) — prediction target


class TyphoonSequenceDataset(Dataset):
    def __init__(
        self,
        meta_df: pd.DataFrame,
        zarr_path: Path,
        t_in: int = 6,
        typhoon_ids: list[str] | None = None,
    ):
        import zarr
        _store = zarr.open(str(zarr_path))
        if hasattr(_store, "oindex"):
            self.zarr = _store
        else:
            self.zarr = zarr.open_array(str(zarr_path), mode="r")
        self.t_in    = t_in
        self.windows: list[tuple[list[int], int]] = []

        ids = typhoon_ids if typhoon_ids is not None else meta_df["typhoon_id"].unique().tolist()
        for tid in ids:
            grp = meta_df[meta_df["typhoon_id"] == tid].sort_values("frame_idx")
            fi  = grp["frame_idx"].tolist()
            if len(fi) < t_in + 1:
                continue
            for i in range(len(fi) - t_in):
                self.windows.append((fi[i : i + t_in], fi[i + t_in]))

        self._meta = meta_df.set_index("frame_idx")

    def __len__(self) -> int:
        return len(self.windows)

    def _read_frame(self, fi: int) -> np.ndarray:
        if hasattr(self.zarr, "oindex"):
            return np.asarray(self.zarr[fi, 0]).astype(np.float32)
        return np.asarray(self.zarr.oindex[fi, 0]).astype(np.float32)

    def _row(self, fi: int) -> np.ndarray:
        r = self._meta.loc[fi]
        return np.array([r["lat"], r["lon"], r["pressure"], r["wind"]], dtype=np.float32)

    def __getitem__(self, idx: int) -> TyphoonWindow:
        in_idxs, tgt_idx = self.windows[idx]

        imgs_in = np.stack(
            [(self._read_frame(i) - BT_MEAN) / BT_STD for i in in_idxs], axis=0
        )
        img_tgt = (self._read_frame(tgt_idx) - BT_MEAN) / BT_STD

        meta_in      = np.stack([self._row(i) for i in in_idxs], axis=0)
        meta_tgt_abs = self._row(tgt_idx)
        meta_tgt_norm = (meta_tgt_abs[:2] - META_MEAN[:2]) / META_STD[:2]
        meta_in_norm  = (meta_in - META_MEAN) / META_STD

        return TyphoonWindow(
            images_in    = torch.from_numpy(imgs_in[:, None, :, :]),
            meta_in      = torch.from_numpy(meta_in_norm),
            image_tgt    = torch.from_numpy(img_tgt[None]),
            meta_tgt_abs = torch.from_numpy(meta_tgt_norm),
        )


def make_splits(
    meta_df: pd.DataFrame,
    zarr_path: Path,
    t_in: int,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[TyphoonSequenceDataset, TyphoonSequenceDataset]:
    all_ids = sorted(meta_df["typhoon_id"].unique())
    rng = np.random.default_rng(seed)
    rng.shuffle(all_ids)
    n_val     = max(1, int(len(all_ids) * val_ratio))
    val_ids   = all_ids[:n_val]
    train_ids = all_ids[n_val:]
    return (
        TyphoonSequenceDataset(meta_df, zarr_path, t_in, train_ids),
        TyphoonSequenceDataset(meta_df, zarr_path, t_in, val_ids),
    )


# ── Model ─────────────────────────────────────────────────────────────────────

class ConvLSTMCell(nn.Module):
    def __init__(self, in_ch: int, hidden_ch: int, kernel: int = 3):
        super().__init__()
        pad = kernel // 2
        self.hidden_ch = hidden_ch
        self.gates = nn.Conv2d(in_ch + hidden_ch, 4 * hidden_ch, kernel, padding=pad)
        # Forget gate bias = 1: helps early training stability
        nn.init.constant_(
            self.gates.bias[hidden_ch : 2 * hidden_ch], 1.0
        )

    def forward(self, x, state):
        B, _, H, W = x.shape
        if state is None:
            h = x.new_zeros(B, self.hidden_ch, H, W)
            c = x.new_zeros(B, self.hidden_ch, H, W)
        else:
            h, c = state
        i, f, g, o = self.gates(torch.cat([x, h], dim=1)).chunk(4, dim=1)
        i, f, o = torch.sigmoid(i), torch.sigmoid(f), torch.sigmoid(o)
        c = f * c + i * torch.tanh(g)
        h = o * torch.tanh(c)
        return h, c


class MetaFiLM(nn.Module):
    def __init__(self, hidden_ch: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, hidden_ch), nn.SiLU(),
            nn.Linear(hidden_ch, 2 * hidden_ch),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, latlon):
        out = self.net(latlon)
        gamma, beta = out.chunk(2, dim=-1)
        return (1.0 + gamma).unsqueeze(-1).unsqueeze(-1), beta.unsqueeze(-1).unsqueeze(-1)


class TyphoonConvLSTM_v1(nn.Module):
    """
    Same ConvLSTM architecture as v0 with two changes:
    - forget gate bias initialised to 1 (reduces early explosion risk)
    - scalar head predicts absolute normalised (lat, lon) instead of delta
    """

    def __init__(self, img_hw: tuple[int, int] = (256, 256)):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv2d(1,  16, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(),
        )
        self.clstm1 = ConvLSTMCell(32, 64)
        self.clstm2 = ConvLSTMCell(64, 64)
        self.film1  = MetaFiLM(64)
        self.film2  = MetaFiLM(64)
        self.dec = nn.Sequential(
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1), nn.ReLU(),
            nn.ConvTranspose2d(32, 16, 4, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(16, 1, 3, padding=1),
        )
        # Predicts absolute normalised (lat, lon) of next frame
        self.scalar_head = nn.Sequential(
            nn.Linear(64, 64), nn.ReLU(),
            nn.Linear(64, 2),
        )

    def forward(self, images_in, meta_in):
        """
        images_in: (B, T, 1, H, W)
        meta_in:   (B, T, 4)  normalised
        returns:   pred_img (B,1,H,W),  pred_latlon_norm (B,2) absolute normalised
        """
        B, T, C, H, W = images_in.shape
        s1 = s2 = None
        for t in range(T):
            latlon = meta_in[:, t, :2]
            feat   = self.enc(images_in[:, t])
            h1, c1 = self.clstm1(feat, s1)
            g1, b1 = self.film1(latlon)
            h1 = g1 * h1 + b1; s1 = (h1, c1)
            h2, c2 = self.clstm2(h1, s2)
            g2, b2 = self.film2(latlon)
            h2 = g2 * h2 + b2; s2 = (h2, c2)

        pred_img    = self.dec(h2)
        pred_latlon = self.scalar_head(h2.mean(dim=(-2, -1)))
        return pred_img, pred_latlon


# ── Training loop with scheduled sampling ─────────────────────────────────────

def run_epoch(
    model: TyphoonConvLSTM_v1,
    loader: DataLoader,
    optimiser: torch.optim.Optimizer | None,
    device: torch.device,
    lam: float,
    ss_prob: float = 0.0,
    desc: str = "",
) -> dict[str, float]:
    training = optimiser is not None
    model.train(training)
    mse = nn.MSELoss()
    tot = img_tot = meta_tot = 0.0

    pbar = _pbar(loader, desc=desc, leave=False,
                 bar_format="{l_bar}{bar:24}{r_bar}")

    with torch.set_grad_enabled(training):
        for batch in pbar:
            imgs_in  = batch.images_in.to(device)      # (B, T, 1, H, W)
            meta_in  = batch.meta_in.to(device)        # (B, T, 4)
            img_tgt  = batch.image_tgt.to(device)      # (B, 1, H, W)
            meta_tgt = batch.meta_tgt_abs.to(device)   # (B, 2)

            # Scheduled sampling: replace frames with model predictions
            if training and ss_prob > 0.0:
                B, T, C, H, W = imgs_in.shape
                imgs_ss = imgs_in.clone()
                with torch.no_grad():
                    for t in range(1, T):
                        mask = torch.rand(B, device=device) < ss_prob
                        if not mask.any():
                            continue
                        pad_len    = T - t
                        prefix_imgs = imgs_ss[:, :t]
                        prefix_meta = meta_in[:, :t]
                        if pad_len > 0:
                            prefix_imgs = torch.cat([
                                torch.zeros(B, pad_len, C, H, W, device=device),
                                prefix_imgs,
                            ], dim=1)
                            prefix_meta = torch.cat([
                                meta_in[:, :pad_len], prefix_meta,
                            ], dim=1)
                        pred_t, _ = model(prefix_imgs, prefix_meta)
                        imgs_ss[mask, t] = pred_t[mask]
                imgs_in = imgs_ss

            pred_img, pred_latlon = model(imgs_in, meta_in)

            l_img  = mse(pred_img,   img_tgt)
            l_meta = mse(pred_latlon, meta_tgt)
            loss   = l_img + lam * l_meta

            if training:
                optimiser.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                if not (torch.isfinite(loss) and loss.item() < 1e6):
                    optimiser.zero_grad()
                else:
                    optimiser.step()

            B_n = imgs_in.size(0)
            if torch.isfinite(loss) and loss.item() < 1e6:
                tot      += loss.item()   * B_n
                img_tot  += l_img.item()  * B_n
                meta_tot += l_meta.item() * B_n

            if hasattr(pbar, "set_postfix"):
                pbar.set_postfix(loss=f"{loss.item():.4f}", ss=f"{ss_prob:.2f}")

    N = len(loader.dataset)
    return {"loss": tot / N, "img": img_tot / N, "meta": meta_tot / N}


@torch.no_grad()
def evaluate_samples(model, val_ds, device, n=5):
    model.eval()
    print(f"\n{'':─<50}")
    print(f"{'Sample':>6}  {'lat err':>10}  {'lon err':>10}")
    print(f"{'':─<50}")
    for i in range(min(n, len(val_ds))):
        w = val_ds[i]
        imgs = w.images_in.unsqueeze(0).to(device)
        meta = w.meta_in.unsqueeze(0).to(device)
        _, pred = model(imgs, meta)
        err = np.abs(pred.cpu().squeeze(0).numpy() - w.meta_tgt_abs.numpy()) * META_STD[:2]
        print(f"  {i:>4}   {err[0]:>9.2f}°  {err[1]:>9.2f}°")
    print(f"{'':─<50}\n")


# ── CLI ────────────────────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="convlstm_baseline_v1",
        description="ConvLSTM v1: scheduled sampling + absolute lat/lon prediction.",
    )
    p.add_argument("--benchmark-dir", type=Path,
                   default=PROJECT_ROOT / "data" / "benchmark" / "typhoon_prediction")
    p.add_argument("--epochs",     type=int,   default=50)
    p.add_argument("--batch-size", type=int,   default=4)
    p.add_argument("--lr",         type=float, default=5e-4)
    p.add_argument("--lam",        type=float, default=1.0)
    p.add_argument("--ss-max",     type=float, default=0.5,
                   help="Max scheduled-sampling probability (reached at final epoch).")
    p.add_argument("--ckpt-dir",   type=Path,
                   default=PROJECT_ROOT / "models" / "checkpoints")
    p.add_argument("--eval-only",  action="store_true")
    p.add_argument("--device",     default="auto")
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
    args   = build_parser().parse_args(argv)
    device = resolve_device(args.device)
    print(f"Device: {device}")

    cfg_path = args.benchmark_dir / "config.yaml"
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)

    t_in      = cfg["params"]["input_frames"]
    zarr_path = Path(cfg["processed_dir"]) / "images.zarr"

    print(f"Benchmark : {args.benchmark_dir}")
    print(f"T_in      : {t_in}  SS-max: {args.ss_max}")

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

    model = TyphoonConvLSTM_v1(img_hw=(256, 256)).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Parameters: {n_params:,}")

    ckpt_dir  = args.ckpt_dir
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / "convlstm_v1_best.pt"

    if args.eval_only:
        if not ckpt_path.exists():
            print(f"No checkpoint at {ckpt_path}"); sys.exit(1)
        model.load_state_dict(torch.load(ckpt_path, map_location=device))
        m = run_epoch(model, val_loader, None, device, args.lam)
        print(f"Val  loss={m['loss']:.4f}  img={m['img']:.4f}  meta={m['meta']:.4f}")
        evaluate_samples(model, val_ds, device)
        return

    optimiser     = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler     = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=args.epochs)

    best_val = math.inf
    hdr = (f"\n{'Epoch':>5}  {'train_loss':>10}  {'train_img':>10}  {'train_meta':>11}  "
           f"{'val_loss':>9}  {'val_img':>8}  {'val_meta':>9}  "
           f"{'ss_p':>5}  {'ep_time':>8}  {'ETA':>9}")
    print(hdr)
    print("─" * 106)

    epoch_times: list[float] = []
    t_train_start = time.time()

    for epoch in range(1, args.epochs + 1):
        ss_prob = args.ss_max * (epoch - 1) / max(1, args.epochs - 1)

        t0 = time.time()
        tr = run_epoch(model, train_loader, optimiser, device, args.lam,
                       ss_prob=ss_prob, desc=f"Ep {epoch}/{args.epochs} train")
        va = run_epoch(model, val_loader,   None,      device, args.lam,
                       ss_prob=0.0,      desc=f"Ep {epoch}/{args.epochs} val  ")
        scheduler.step()
        ep_secs = time.time() - t0
        epoch_times.append(ep_secs)

        improved = va["loss"] < best_val
        if improved:
            best_val = va["loss"]
            torch.save(model.state_dict(), ckpt_path)

        recent   = epoch_times[-3:]
        eta_secs = (sum(recent) / len(recent)) * (args.epochs - epoch)

        mark = " ✓" if improved else ""
        print(f"{epoch:>5}  {tr['loss']:>10.4f}  {tr['img']:>10.4f}  {tr['meta']:>11.4f}  "
              f"{va['loss']:>9.4f}  {va['img']:>8.4f}  {va['meta']:>9.4f}  "
              f"{ss_prob:>5.2f}  {_fmt_duration(ep_secs):>8}  {_fmt_duration(eta_secs):>9}{mark}")

    total_secs = time.time() - t_train_start
    print(f"\nBest val loss: {best_val:.4f}  (checkpoint: {ckpt_path})")
    print(f"Total training time: {_fmt_duration(total_secs)}")
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    evaluate_samples(model, val_ds, device)


if __name__ == "__main__":
    main()
