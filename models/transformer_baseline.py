#!/usr/bin/env python3
"""
Cuboid Space-Time Transformer baseline for typhoon prediction.

Inspired by Earthformer (Gao et al., NeurIPS 2022) and EF Sat2Rad
(Liu et al., AMS AIES 2024, arXiv 2310.19515).

Architecture
------------
Encoder (per-frame CNN):
  Conv×2  1→64 ch, stride-2×2: 256→64 px

Cuboid attention stack (T frames in parallel):
  × N_BLOCKS of:
    3D local-window attention over (t_win × h_win × w_win) cuboids
      — jointly attends space AND time within each cuboid
      — sequence length = t_win*h_win*w_win (default 2*8*8 = 128 tokens)
    + residual LayerNorm + FFN

Image decoder:
  ConvTranspose ×2 (64→256 px)

Scalar head:
  GAP(last-frame features) ++ last_meta → MLP → Δ(lat, lon, P, wind)

Why cuboid attention vs. factorised attention
---------------------------------------------
Factorised (previous):  spatial attention per frame → temporal attention per pixel
  — two serial decoupled steps; (t=0, h=3, w=4) cannot directly attend to
    (t=1, h=4, w=5) within one block.
Cuboid (this version):  each (t_win, h_win, w_win) patch is one joint sequence
  — position (t=0, h=3, w=4) attends directly to (t=1, h=4, w=5) inside the
    same cuboid window, capturing typhoon-eye motion naturally.
  — cost O(T·H·W · (t_win·h_win·w_win)²) — same order as factorised.

Usage
-----
  python models/transformer_baseline.py                  # train
  python models/transformer_baseline.py --eval-only      # evaluate
  python models/transformer_baseline.py --epochs 50 --batch-size 8 --lr 3e-4
  python models/transformer_baseline.py --t-win 3 --win-size 8  # larger cuboids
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

# ── Constants (same as ConvLSTM baseline for direct comparison) ───────────────

BT_MEAN  = 250.0
BT_STD   = 30.0
META_MEAN = np.array([20.0, 140.0, 990.0,  30.0], dtype=np.float32)
META_STD  = np.array([10.0,  20.0,  15.0,  20.0], dtype=np.float32)

# ── Dataset (identical to convlstm_baseline) ──────────────────────────────────

class TyphoonWindow(NamedTuple):
    images_in:   torch.Tensor   # (T_in, 1, H, W)
    meta_in:     torch.Tensor   # (T_in, 4)  full meta kept for FiLM lat/lon
    image_tgt:   torch.Tensor   # (1, H, W)
    meta_tgt:    torch.Tensor   # (4,)
    meta_delta:  torch.Tensor   # (2,)  Δ(lat, lon) normalised only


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
        self.t_in  = t_in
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

    def __getitem__(self, idx: int) -> TyphoonWindow:
        in_idxs, tgt_idx = self.windows[idx]

        def _read_frame(fi: int) -> np.ndarray:
            if hasattr(self.zarr, "oindex"):
                return np.asarray(self.zarr[fi, 0])
            return np.asarray(self.zarr.oindex[fi, 0])

        imgs_in = np.stack(
            [_read_frame(i) for i in in_idxs], axis=0
        ).astype(np.float32)
        img_tgt = _read_frame(tgt_idx).astype(np.float32)

        imgs_in = (imgs_in - BT_MEAN) / BT_STD
        img_tgt = (img_tgt - BT_MEAN) / BT_STD

        def _row(fi: int) -> np.ndarray:
            r = self._meta.loc[fi]
            return np.array([r["lat"], r["lon"], r["pressure"], r["wind"]], dtype=np.float32)

        meta_in      = np.stack([_row(i) for i in in_idxs], axis=0)
        meta_tgt_abs = _row(tgt_idx)
        # Only track Δ(lat, lon); pressure/wind are implicit in the image
        meta_delta   = (meta_tgt_abs[:2] - meta_in[-1, :2]) / META_STD[:2]
        meta_in_norm = (meta_in - META_MEAN) / META_STD

        return TyphoonWindow(
            images_in  = torch.from_numpy(imgs_in[:, None, :, :]),
            meta_in    = torch.from_numpy(meta_in_norm),
            image_tgt  = torch.from_numpy(img_tgt[None]),
            meta_tgt   = torch.from_numpy(meta_tgt_abs),
            meta_delta = torch.from_numpy(meta_delta),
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


# ── Cuboid attention building blocks ──────────────────────────────────────────

class MetaFiLM(nn.Module):
    """
    Feature-wise Linear Modulation conditioned on (lat, lon).

    Learns per-channel scale γ and shift β from a 2-D geographic coordinate,
    so every attention block knows where in the world the typhoon is.

    Input:  (N, 2)  — normalised (lat, lon)
    Output: γ (N, dim), β (N, dim)  — applied as  x = γ·x + β
    """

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
        return 1.0 + gamma, beta   # residual init: γ≈1, β≈0


class CuboidAttention(nn.Module):
    """
    3D local-window (cuboid) self-attention over (t_win, h_win, w_win) patches.

    Input / output:  (B, T, C, H, W)

    Jointly attends across space *and* time within each cuboid, so that
    features at (t=0, h=3, w=4) can directly interact with (t=1, h=4, w=5).
    Pads T/H/W to multiples of window size as needed.

    Uses learnable 3-D relative position bias (following Swin / Earthformer).
    """

    def __init__(
        self,
        dim: int,
        t_win: int,
        h_win: int,
        w_win: int,
        n_heads: int,
        dropout: float = 0.0,
    ):
        super().__init__()
        assert dim % n_heads == 0
        self.t_win    = t_win
        self.h_win    = h_win
        self.w_win    = w_win
        self.n_heads  = n_heads
        self.head_dim = dim // n_heads
        self.scale    = self.head_dim ** -0.5

        self.qkv  = nn.Linear(dim, 3 * dim, bias=False)
        self.proj = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)

        # 3-D relative position bias table: (2T-1)*(2H-1)*(2W-1) entries
        n_bias = (2 * t_win - 1) * (2 * h_win - 1) * (2 * w_win - 1)
        self.rel_bias = nn.Parameter(torch.zeros(n_bias, n_heads))
        nn.init.trunc_normal_(self.rel_bias, std=0.02)
        self._register_rel_index(t_win, h_win, w_win)

    def _register_rel_index(self, wt: int, wh: int, ww: int) -> None:
        ct = torch.arange(wt)
        ch = torch.arange(wh)
        cw = torch.arange(ww)
        grid = torch.stack(
            torch.meshgrid(ct, ch, cw, indexing="ij")
        )                                                      # (3, wt, wh, ww)
        flat = grid.flatten(1)                                 # (3, wt*wh*ww)
        rel  = flat[:, :, None] - flat[:, None, :]            # (3, N, N)
        rel[0] += wt - 1
        rel[1] += wh - 1
        rel[2] += ww - 1
        idx = rel[0] * (2 * wh - 1) * (2 * ww - 1) + rel[1] * (2 * ww - 1) + rel[2]
        self.register_buffer("rel_idx", idx)                   # (N, N)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, T, C, H, W) — returns same shape."""
        B, T, C, H, W = x.shape
        wt, wh, ww = self.t_win, self.h_win, self.w_win

        # Pad T/H/W to multiples of window size
        # F.pad order: last dim first → (W, H, C, T) for a 5-D tensor
        pad_t = (wt - T % wt) % wt
        pad_h = (wh - H % wh) % wh
        pad_w = (ww - W % ww) % ww
        if pad_t or pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h, 0, 0, 0, pad_t))

        Tp, Hp, Wp = x.shape[1], x.shape[3], x.shape[4]
        nt, nh, nw = Tp // wt, Hp // wh, Wp // ww
        N_cub = wt * wh * ww     # tokens per cuboid
        BN    = B * nt * nh * nw  # total cuboids

        # (B, Tp, C, Hp, Wp) → permute to (..., C) → cuboid partition
        x = x.permute(0, 1, 3, 4, 2)                          # (B, Tp, Hp, Wp, C)
        x = x.view(B, nt, wt, nh, wh, nw, ww, C)
        x = x.permute(0, 1, 3, 5, 2, 4, 6, 7)                # (B, nt, nh, nw, wt, wh, ww, C)
        x = x.reshape(BN, N_cub, C)

        # Multi-head self-attention within each cuboid
        qkv = self.qkv(x).reshape(BN, N_cub, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(2)
        q = q.transpose(1, 2)                                  # (BN, heads, N_cub, d)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        attn = (q @ k.transpose(-2, -1)) * self.scale
        bias = self.rel_bias[self.rel_idx].permute(2, 0, 1).unsqueeze(0)  # (1, h, N, N)
        attn = self.drop((attn + bias).softmax(dim=-1))

        out = (attn @ v).transpose(1, 2).reshape(BN, N_cub, C)
        out = self.proj(out)

        # Reverse cuboid partition
        out = out.view(B, nt, nh, nw, wt, wh, ww, C)
        out = out.permute(0, 1, 4, 2, 5, 3, 6, 7)             # (B, nt, wt, nh, wh, nw, ww, C)
        out = out.reshape(B, Tp, Hp, Wp, C)

        # Trim padding → (B, T, H, W, C) → (B, T, C, H, W)
        return out[:, :T, :H, :W, :].permute(0, 1, 4, 2, 3).contiguous()


class FFN(nn.Module):
    def __init__(self, dim: int, expand: int = 4, dropout: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim * expand), nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * expand, dim),
            nn.Dropout(dropout),
        )
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: arbitrary shape ending in C
        shape = x.shape
        flat  = x.reshape(-1, shape[-1])
        return x + self.net(flat).reshape(shape)


class CuboidST_Block(nn.Module):
    """
    Cuboid space-time attention block with FiLM conditioning on (lat, lon).

      Pre-norm → CuboidAttention → residual
      → FiLM(lat, lon) modulation
      → FFN
    """

    def __init__(
        self,
        dim: int,
        t_win: int,
        h_win: int,
        w_win: int,
        n_heads: int,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.attn = CuboidAttention(dim, t_win, h_win, w_win, n_heads, dropout)
        self.film = MetaFiLM(in_dim=2, feat_dim=dim)
        self.ffn  = FFN(dim, dropout=dropout)

    def forward(self, x: torch.Tensor, latlon: torch.Tensor) -> torch.Tensor:
        """
        x:      (B, T, C, H, W)
        latlon: (B, T, 2)  normalised lat/lon for each time step
        """
        B, T, C, H, W = x.shape

        # Pre-norm → cuboid attention → residual
        x_perm = x.permute(0, 1, 3, 4, 2)                     # (B, T, H, W, C)
        x_norm = self.norm(x_perm).permute(0, 1, 4, 2, 3)     # (B, T, C, H, W)
        x = x + self.attn(x_norm)

        # FiLM: condition on mean lat/lon over T (stable location signal)
        # gamma/beta: (B, C); broadcast over (T, H, W)
        gamma, beta = self.film(latlon.mean(dim=1))            # (B, C) each
        gamma = gamma.view(B, 1, C, 1, 1)
        beta  = beta.view(B, 1, C, 1, 1)
        x = gamma * x + beta

        # FFN
        x_perm = x.permute(0, 1, 3, 4, 2)                     # (B, T, H, W, C)
        x = self.ffn(x_perm).permute(0, 1, 4, 2, 3)
        return x


# ── Full model ─────────────────────────────────────────────────────────────────

class TyphoonTransformer(nn.Module):
    """
    Cuboid Space-Time Transformer for single-step typhoon prediction.

    Default hyper-parameters are lightweight enough for CPU/MPS debugging;
    scale up dim/n_blocks/n_heads for GPU training.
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

        # Spatial encoder: 256 → 64 px, 1 → dim channels
        self.enc = nn.Sequential(
            nn.Conv2d(1,      dim // 2, 3, stride=2, padding=1), nn.GELU(),  # →128
            nn.Conv2d(dim//2, dim,      3, stride=2, padding=1), nn.GELU(),  # →64
        )

        # Cuboid ST blocks
        self.blocks = nn.ModuleList([
            CuboidST_Block(dim, t_win, h_win, w_win, n_heads, dropout)
            for _ in range(n_blocks)
        ])

        # Image decoder (from the last-frame hidden features)
        self.dec = nn.Sequential(
            nn.ConvTranspose2d(dim,      dim // 2, 4, stride=2, padding=1), nn.GELU(),  # →128
            nn.ConvTranspose2d(dim // 2, dim // 4, 4, stride=2, padding=1), nn.GELU(),  # →256
            nn.Conv2d(dim // 4, 1, 3, padding=1),
        )

        # Scalar head: GAP(last-frame features) → Δ(lat, lon) only.
        # Wind / pressure are implicit in the image; lat/lon conditioning
        # is already injected via FiLM, so no extra meta concat needed.
        self.scalar_head = nn.Sequential(
            nn.Linear(dim, 64), nn.GELU(),
            nn.Linear(64, 2),
        )

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(
        self,
        images_in: torch.Tensor,  # (B, T, 1, H, W)
        meta_in:   torch.Tensor,  # (B, T, 4)  — lat/lon/P/wind (normalised)
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, _, H, W = images_in.shape

        # Extract only lat/lon for FiLM conditioning
        latlon = meta_in[:, :, :2]   # (B, T, 2)

        # Encode each frame with shared CNN weights
        feats = torch.stack(
            [self.enc(images_in[:, t]) for t in range(T)], dim=1
        )  # (B, T, dim, H/4, W/4)

        # Cuboid ST attention with geographic FiLM conditioning
        x = feats
        for blk in self.blocks:
            x = blk(x, latlon)       # (B, T, dim, H/4, W/4)

        # Use only the last time step for decoding
        last = x[:, -1]              # (B, dim, H/4, W/4)

        pred_img   = self.dec(last)                 # (B, 1, H, W)
        gap        = last.mean(dim=(-2, -1))        # (B, dim)
        pred_delta = self.scalar_head(gap)          # (B, 2)  Δ(lat, lon)

        return pred_img, pred_delta


# ── Training helpers ───────────────────────────────────────────────────────────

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
    mse = nn.MSELoss()
    tot = img_tot = meta_tot = 0.0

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
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                # Skip update if loss has exploded (protects weights from corruption)
                if not (torch.isfinite(loss) and loss.item() < 1e6):
                    optimiser.zero_grad()
                else:
                    optimiser.step()

            n = imgs_in.size(0)
            # Only accumulate non-exploded losses to keep epoch stats meaningful
            if torch.isfinite(loss) and loss.item() < 1e6:
                tot      += loss.item() * n
                img_tot  += l_img.item() * n
                meta_tot += l_meta.item() * n

            if hasattr(pbar, "set_postfix"):
                pbar.set_postfix(loss=f"{loss.item():.4f}")

    N = len(loader.dataset)
    return {"loss": tot / N, "img": img_tot / N, "meta": meta_tot / N}


@torch.no_grad()
def evaluate_samples(
    model: nn.Module,
    val_ds: TyphoonSequenceDataset,
    device: torch.device,
    n: int = 5,
) -> None:
    model.eval()
    print(f"\n{'':─<50}")
    print(f"{'Sample':>6}  {'Δlat err':>10}  {'Δlon err':>10}")
    print(f"{'':─<50}")
    for i in range(min(n, len(val_ds))):
        w = val_ds[i]
        imgs = w.images_in.unsqueeze(0).to(device)
        meta = w.meta_in.unsqueeze(0).to(device)
        _, pred_delta = model(imgs, meta)
        err = np.abs(pred_delta.cpu().squeeze(0).numpy() - w.meta_delta.numpy()) * META_STD[:2]
        print(f"  {i:>4}   {err[0]:>9.2f}°  {err[1]:>9.2f}°")
    print(f"{'':─<50}\n")


# ── CLI ────────────────────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="transformer_baseline",
        description="Cuboid Space-Time Transformer typhoon prediction baseline.",
    )
    p.add_argument("--benchmark-dir", type=Path,
                   default=PROJECT_ROOT / "data" / "benchmark" / "typhoon_prediction")
    p.add_argument("--epochs",     type=int,   default=30)
    p.add_argument("--batch-size", type=int,   default=4)
    p.add_argument("--lr",         type=float, default=5e-4)
    p.add_argument("--lam",        type=float, default=10.0)
    p.add_argument("--dim",        type=int,   default=64,
                   help="Feature dimension (channel width).")
    p.add_argument("--n-blocks",   type=int,   default=4,
                   help="Number of cuboid ST blocks.")
    p.add_argument("--n-heads",    type=int,   default=4,
                   help="Number of attention heads.")
    p.add_argument("--t-win",      type=int,   default=2,
                   help="Temporal window size for cuboid attention.")
    p.add_argument("--win-size",   type=int,   default=8,
                   help="Spatial window size h_win = w_win for cuboid attention.")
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

    model = TyphoonTransformer(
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
    print(f"Cuboid window: ({args.t_win}, {args.win_size}, {args.win_size})  "
          f"tokens/cuboid: {args.t_win * args.win_size * args.win_size}")

    ckpt_dir  = args.ckpt_dir
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / "transformer_best.pt"

    if args.eval_only:
        if not ckpt_path.exists():
            print(f"No checkpoint at {ckpt_path}")
            sys.exit(1)
        model.load_state_dict(torch.load(ckpt_path, map_location=device))
        m = run_epoch(model, val_loader, None, device, args.lam)
        print(f"Val  loss={m['loss']:.4f}  img={m['img']:.4f}  meta={m['meta']:.4f}")
        evaluate_samples(model, val_ds, device)
        return

    # Warmup + cosine schedule
    optimiser = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    warmup_epochs = max(1, args.epochs // 10)

    def lr_lambda(epoch: int) -> float:
        if epoch < warmup_epochs:
            return (epoch + 1) / warmup_epochs
        progress = (epoch - warmup_epochs) / max(1, args.epochs - warmup_epochs)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimiser, lr_lambda)

    best_val = math.inf
    hdr = (f"\n{'Epoch':>5}  {'train_loss':>10}  {'train_img':>10}  {'train_meta':>11}  "
           f"{'val_loss':>9}  {'val_img':>8}  {'val_meta':>9}  {'lr':>8}  {'ep_time':>8}  {'ETA':>9}")
    print(hdr)
    print("─" * 106)

    epoch_times: list[float] = []
    t_train_start = time.time()

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        tr = run_epoch(model, train_loader, optimiser, device, args.lam,
                       desc=f"Ep {epoch}/{args.epochs} train")
        va = run_epoch(model, val_loader,   None,      device, args.lam,
                       desc=f"Ep {epoch}/{args.epochs} val  ")
        lr = scheduler.get_last_lr()[0]
        scheduler.step()
        ep_secs = time.time() - t0
        epoch_times.append(ep_secs)

        improved = va["loss"] < best_val
        if improved:
            best_val = va["loss"]
            torch.save(model.state_dict(), ckpt_path)

        recent  = epoch_times[-3:]
        eta_secs = (sum(recent) / len(recent)) * (args.epochs - epoch)

        mark = " ✓" if improved else ""
        print(f"{epoch:>5}  {tr['loss']:>10.4f}  {tr['img']:>10.4f}  {tr['meta']:>11.4f}  "
              f"{va['loss']:>9.4f}  {va['img']:>8.4f}  {va['meta']:>9.4f}  {lr:>8.2e}  "
              f"{_fmt_duration(ep_secs):>8}  {_fmt_duration(eta_secs):>9}{mark}")

    total_secs = time.time() - t_train_start
    print(f"\nBest val loss: {best_val:.4f}  (checkpoint: {ckpt_path})")
    print(f"Total training time: {_fmt_duration(total_secs)}")
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    evaluate_samples(model, val_ds, device)


if __name__ == "__main__":
    main()
