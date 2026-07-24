#!/usr/bin/env python3
"""
Cuboid Space-Time Transformer — v1 (exposure-bias fixes)

Changes vs transformer_baseline.py
-----------------------------------
1. Scheduled Sampling (fix image blur accumulation)
   Training randomly replaces input frames with the model's own predictions,
   with probability that rises linearly from 0 to --ss-max over training.
   This closes the train/inference distribution gap (exposure bias).

2. Absolute lat/lon prediction (fix track divergence)
   The scalar head now predicts absolute normalised (lat, lon) of the *next*
   frame instead of Δ(lat, lon).  At inference the predicted position is used
   directly — no cumulative addition, so errors don't compound across steps.

Usage
-----
  python models/transformer_baseline_v1.py
  python models/transformer_baseline_v1.py --epochs 50 --ss-max 0.5
  python models/transformer_baseline_v1.py --eval-only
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
import torch.nn.functional as F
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
    meta_tgt_abs: torch.Tensor   # (2,)  absolute lat/lon (normalised) — prediction target


class TyphoonSequenceDataset(Dataset):
    """
    Sliding-window dataset.  When ss_prob > 0 and a model is supplied,
    each input frame is replaced with a model prediction with that probability
    (scheduled sampling).  At ss_prob=0 this is identical to the v0 dataset.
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

        # Target: absolute normalised lat/lon of next frame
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
    n_val    = max(1, int(len(all_ids) * val_ratio))
    val_ids  = all_ids[:n_val]
    train_ids = all_ids[n_val:]
    return (
        TyphoonSequenceDataset(meta_df, zarr_path, t_in, train_ids),
        TyphoonSequenceDataset(meta_df, zarr_path, t_in, val_ids),
    )


# ── Model (same architecture as v0) ───────────────────────────────────────────

class MetaFiLM(nn.Module):
    def __init__(self, in_dim: int, feat_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, feat_dim), nn.SiLU(),
            nn.Linear(feat_dim, 2 * feat_dim),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, cond: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.net(cond)
        gamma, beta = out.chunk(2, dim=-1)
        return 1.0 + gamma, beta


class CuboidAttention(nn.Module):
    def __init__(self, dim, t_win, h_win, w_win, n_heads, dropout=0.0):
        super().__init__()
        assert dim % n_heads == 0
        self.t_win = t_win; self.h_win = h_win; self.w_win = w_win
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.scale = self.head_dim ** -0.5
        self.qkv  = nn.Linear(dim, 3 * dim, bias=False)
        self.proj = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)
        n_bias = (2 * t_win - 1) * (2 * h_win - 1) * (2 * w_win - 1)
        self.rel_bias = nn.Parameter(torch.zeros(n_bias, n_heads))
        nn.init.trunc_normal_(self.rel_bias, std=0.02)
        self._register_rel_index(t_win, h_win, w_win)

    def _register_rel_index(self, wt, wh, ww):
        ct = torch.arange(wt); ch = torch.arange(wh); cw = torch.arange(ww)
        grid = torch.stack(torch.meshgrid(ct, ch, cw, indexing="ij")).flatten(1)  # (3, N)
        rel  = grid[:, :, None] - grid[:, None, :]
        rel[0] += wt - 1; rel[1] += wh - 1; rel[2] += ww - 1
        idx = rel[0] * (2 * wh - 1) * (2 * ww - 1) + rel[1] * (2 * ww - 1) + rel[2]
        self.register_buffer("rel_idx", idx)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C, H, W = x.shape
        wt, wh, ww = self.t_win, self.h_win, self.w_win
        pad_t = (wt - T % wt) % wt
        pad_h = (wh - H % wh) % wh
        pad_w = (ww - W % ww) % ww
        if pad_t or pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h, 0, 0, 0, pad_t))
        Tp, Hp, Wp = x.shape[1], x.shape[3], x.shape[4]
        nt, nh, nw = Tp // wt, Hp // wh, Wp // ww
        N_cub = wt * wh * ww
        BN    = B * nt * nh * nw
        x = x.permute(0, 1, 3, 4, 2).view(B, nt, wt, nh, wh, nw, ww, C)
        x = x.permute(0, 1, 3, 5, 2, 4, 6, 7).reshape(BN, N_cub, C)
        qkv = self.qkv(x).reshape(BN, N_cub, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(2)
        q = q.transpose(1, 2); k = k.transpose(1, 2); v = v.transpose(1, 2)
        attn = (q @ k.transpose(-2, -1)) * self.scale
        bias = self.rel_bias[self.rel_idx].permute(2, 0, 1).unsqueeze(0)
        attn = self.drop((attn + bias).softmax(dim=-1))
        out  = (attn @ v).transpose(1, 2).reshape(BN, N_cub, C)
        out  = self.proj(out).view(B, nt, nh, nw, wt, wh, ww, C)
        out  = out.permute(0, 1, 4, 2, 5, 3, 6, 7).reshape(B, Tp, Hp, Wp, C)
        return out[:, :T, :H, :W, :].permute(0, 1, 4, 2, 3).contiguous()


class FFN(nn.Module):
    def __init__(self, dim, expand=4, dropout=0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim * expand), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(dim * expand, dim), nn.Dropout(dropout),
        )
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        shape = x.shape
        return x + self.net(x.reshape(-1, shape[-1])).reshape(shape)


class CuboidST_Block(nn.Module):
    def __init__(self, dim, t_win, h_win, w_win, n_heads, dropout=0.0):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.attn = CuboidAttention(dim, t_win, h_win, w_win, n_heads, dropout)
        self.film = MetaFiLM(in_dim=2, feat_dim=dim)
        self.ffn  = FFN(dim, dropout=dropout)

    def forward(self, x, latlon):
        B, T, C, H, W = x.shape
        x_norm = self.norm(x.permute(0,1,3,4,2)).permute(0,1,4,2,3)
        x = x + self.attn(x_norm)
        gamma, beta = self.film(latlon.mean(dim=1))
        x = gamma.view(B,1,C,1,1) * x + beta.view(B,1,C,1,1)
        return self.ffn(x.permute(0,1,3,4,2)).permute(0,1,4,2,3)


class TyphoonTransformer_v1(nn.Module):
    """
    Same cuboid architecture as v0.
    Scalar head predicts absolute normalised (lat, lon) instead of delta.
    """

    def __init__(
        self,
        img_hw: tuple[int, int] = (256, 256),
        dim: int       = 64,
        n_blocks: int  = 4,
        n_heads: int   = 4,
        t_win: int     = 2,
        h_win: int     = 8,
        w_win: int     = 8,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv2d(1,      dim // 2, 3, stride=2, padding=1), nn.GELU(),
            nn.Conv2d(dim//2, dim,      3, stride=2, padding=1), nn.GELU(),
        )
        self.blocks = nn.ModuleList([
            CuboidST_Block(dim, t_win, h_win, w_win, n_heads, dropout)
            for _ in range(n_blocks)
        ])
        self.dec = nn.Sequential(
            nn.ConvTranspose2d(dim,      dim // 2, 4, stride=2, padding=1), nn.GELU(),
            nn.ConvTranspose2d(dim // 2, dim // 4, 4, stride=2, padding=1), nn.GELU(),
            nn.Conv2d(dim // 4, 1, 3, padding=1),
        )
        # Predicts absolute normalised (lat, lon) of next frame
        self.scalar_head = nn.Sequential(
            nn.Linear(dim, 64), nn.GELU(),
            nn.Linear(64, 2),
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, images_in, meta_in):
        """
        images_in: (B, T, 1, H, W)
        meta_in:   (B, T, 4)  normalised
        returns:   pred_img (B,1,H,W),  pred_latlon_norm (B,2) absolute normalised
        """
        B, T, _, H, W = images_in.shape
        latlon = meta_in[:, :, :2]
        feats  = torch.stack([self.enc(images_in[:, t]) for t in range(T)], dim=1)
        x = feats
        for blk in self.blocks:
            x = blk(x, latlon)
        last       = x[:, -1]
        pred_img   = self.dec(last)
        pred_latlon = self.scalar_head(last.mean(dim=(-2, -1)))
        return pred_img, pred_latlon


# ── Scheduled-sampling training loop ──────────────────────────────────────────

@torch.no_grad()
def _model_predict_frame(
    model: TyphoonTransformer_v1,
    window_imgs: torch.Tensor,   # (1, T, 1, H, W)
    window_meta: torch.Tensor,   # (1, T, 4)  normalised
) -> torch.Tensor:
    """Return a single predicted frame (1, H, W), normalised."""
    model.eval()
    pred_img, _ = model(window_imgs, window_meta)
    model.train()
    return pred_img.squeeze(0)   # (1, H, W)


def run_epoch(
    model: TyphoonTransformer_v1,
    loader: DataLoader,
    optimiser: torch.optim.Optimizer | None,
    device: torch.device,
    lam: float,
    ss_prob: float = 0.0,
    desc: str = "",
) -> dict[str, float]:
    """
    ss_prob: probability each non-last input frame is replaced with a
             model prediction (scheduled sampling).  0 = teacher forcing only.
    """
    training = optimiser is not None
    model.train(training)
    mse = nn.MSELoss()
    tot = img_tot = meta_tot = 0.0

    pbar = _pbar(loader, desc=desc, leave=False,
                 bar_format="{l_bar}{bar:24}{r_bar}")

    with torch.set_grad_enabled(training):
        for batch in pbar:
            imgs_in    = batch.images_in.to(device)      # (B, T, 1, H, W)
            meta_in    = batch.meta_in.to(device)        # (B, T, 4)
            img_tgt    = batch.image_tgt.to(device)      # (B, 1, H, W)
            meta_tgt   = batch.meta_tgt_abs.to(device)   # (B, 2) absolute normalised

            # ── Scheduled sampling: corrupt input window ──────────────────
            # For each frame position 0..T-2, with probability ss_prob,
            # replace the real frame with a model prediction from the
            # previous prefix.  We do this without gradients to keep the
            # computational graph simple (TBPTT-0 approximation).
            if training and ss_prob > 0.0:
                B, T, C, H, W = imgs_in.shape
                imgs_ss = imgs_in.clone()
                with torch.no_grad():
                    for t in range(1, T):
                        mask = torch.rand(B, device=device) < ss_prob   # (B,)
                        if not mask.any():
                            continue
                        # Predict frame t using prefix 0..t-1 (padded with zeros if t < T)
                        prefix_len = t
                        pad_len    = T - prefix_len
                        prefix_imgs = imgs_ss[:, :prefix_len]            # (B, t, 1, H, W)
                        prefix_meta = meta_in[:, :prefix_len]            # (B, t, 4)
                        if pad_len > 0:
                            prefix_imgs = torch.cat([
                                torch.zeros(B, pad_len, C, H, W, device=device),
                                prefix_imgs,
                            ], dim=1)
                            prefix_meta = torch.cat([
                                meta_in[:, :pad_len],
                                prefix_meta,
                            ], dim=1)
                        pred_t, _ = model(prefix_imgs, prefix_meta)      # (B, 1, H, W)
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

            n = imgs_in.size(0)
            if torch.isfinite(loss) and loss.item() < 1e6:
                tot      += loss.item() * n
                img_tot  += l_img.item() * n
                meta_tot += l_meta.item() * n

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
        pred_np = pred.cpu().squeeze(0).numpy()
        true_np = w.meta_tgt_abs.numpy()
        err = np.abs(pred_np - true_np) * META_STD[:2]
        print(f"  {i:>4}   {err[0]:>9.2f}°  {err[1]:>9.2f}°")
    print(f"{'':─<50}\n")


# ── CLI ────────────────────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="transformer_baseline_v1",
        description="Cuboid Transformer v1: scheduled sampling + absolute lat/lon.",
    )
    p.add_argument("--benchmark-dir", type=Path,
                   default=PROJECT_ROOT / "data" / "benchmark" / "typhoon_prediction")
    p.add_argument("--epochs",     type=int,   default=50)
    p.add_argument("--batch-size", type=int,   default=4)
    p.add_argument("--lr",         type=float, default=5e-4)
    p.add_argument("--lam",        type=float, default=1.0)
    p.add_argument("--dim",        type=int,   default=64)
    p.add_argument("--n-blocks",   type=int,   default=4)
    p.add_argument("--n-heads",    type=int,   default=4)
    p.add_argument("--t-win",      type=int,   default=2)
    p.add_argument("--win-size",   type=int,   default=8)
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

    model = TyphoonTransformer_v1(
        img_hw   = (256, 256),
        dim      = args.dim,
        n_blocks = args.n_blocks,
        n_heads  = args.n_heads,
        t_win    = args.t_win,
        h_win    = args.win_size,
        w_win    = args.win_size,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Parameters: {n_params:,}")

    ckpt_dir  = args.ckpt_dir
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / "transformer_v1_best.pt"

    if args.eval_only:
        if not ckpt_path.exists():
            print(f"No checkpoint at {ckpt_path}"); sys.exit(1)
        model.load_state_dict(torch.load(ckpt_path, map_location=device))
        m = run_epoch(model, val_loader, None, device, args.lam)
        print(f"Val  loss={m['loss']:.4f}  img={m['img']:.4f}  meta={m['meta']:.4f}")
        evaluate_samples(model, val_ds, device)
        return

    optimiser     = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    warmup_epochs = max(1, args.epochs // 10)

    def lr_lambda(epoch: int) -> float:
        if epoch < warmup_epochs:
            return (epoch + 1) / warmup_epochs
        progress = (epoch - warmup_epochs) / max(1, args.epochs - warmup_epochs)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimiser, lr_lambda)

    best_val = math.inf
    hdr = (f"\n{'Epoch':>5}  {'train_loss':>10}  {'train_img':>10}  {'train_meta':>11}  "
           f"{'val_loss':>9}  {'val_img':>8}  {'val_meta':>9}  "
           f"{'lr':>8}  {'ss_p':>5}  {'ep_time':>8}  {'ETA':>9}")
    print(hdr)
    print("─" * 115)

    epoch_times: list[float] = []
    t_train_start = time.time()

    for epoch in range(1, args.epochs + 1):
        # Linearly ramp scheduled-sampling probability 0 → ss_max
        ss_prob = args.ss_max * (epoch - 1) / max(1, args.epochs - 1)

        t0 = time.time()
        tr = run_epoch(model, train_loader, optimiser, device, args.lam,
                       ss_prob=ss_prob, desc=f"Ep {epoch}/{args.epochs} train")
        va = run_epoch(model, val_loader,   None,      device, args.lam,
                       ss_prob=0.0,      desc=f"Ep {epoch}/{args.epochs} val  ")
        lr = scheduler.get_last_lr()[0]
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
              f"{lr:>8.2e}  {ss_prob:>5.2f}  {_fmt_duration(ep_secs):>8}  "
              f"{_fmt_duration(eta_secs):>9}{mark}")

    total_secs = time.time() - t_train_start
    print(f"\nBest val loss: {best_val:.4f}  (checkpoint: {ckpt_path})")
    print(f"Total training time: {_fmt_duration(total_secs)}")
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    evaluate_samples(model, val_ds, device)


if __name__ == "__main__":
    main()
