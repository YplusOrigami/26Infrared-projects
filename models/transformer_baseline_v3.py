#!/usr/bin/env python3
"""
Cuboid Space-Time Transformer — v3 (anti-blur: gradient + FFT magnitude loss)

Architecture
------------
  Same 6-block shift+axial pattern as v2 (unchanged):

    Block 0  Local(2,8,8)          aligned local
    Block 1  Local(2,8,8)+shift    shifted(1,4,4)
    Block 2  Axial-T(6,1,1)        full-T temporal axis, per-pixel
    Block 3  Axial-S(1,8,8)        single-frame spatial windows
    Block 4  Large(3,16,16)        medium-range local
    Block 5  Large(3,16,16)+shift  shifted(1,8,8)

New in v3 — anti-blur loss terms
---------------------------------
  v2 used pure MSE for image reconstruction, which minimises to the
  conditional mean.  The resulting predictions are blurry in a single step
  (pred_std ≈ 0.89 vs GT_std ≈ 0.94) and the blur compounds rapidly in
  autoregressive rollout (pred_std drops to ≈ 0.64 after 12 steps).

  v3 adds two additional loss terms:

  1. Gradient loss  λ_grad · (MSE(∂x pred, ∂x gt) + MSE(∂y pred, ∂y gt))
     First-order finite differences in both spatial dimensions.
     Directly penalises suppression of edges / textures.

  2. FFT magnitude loss  λ_fft · MSE(|FFT(pred)|, |FFT(gt)|)  [ortho-norm]
     Penalises mismatches in the power spectrum across all spatial
     frequencies, forcing the model to reproduce high-frequency content
     that MSE alone is indifferent to.

  Defaults: --lam-grad 1.0  --lam-fft 0.1  (both can be tuned)

Inherits all v2 improvements
-----------------------------
  - Scheduled sampling (exposure bias fix)
  - Absolute lat/lon prediction (track divergence fix)
  - stats accumulation guard (isfinite AND < 1e6)
  - Cyclic-shift Swin-3D cuboid attention with pre-computed mask

Usage
-----
  python models/transformer_baseline_v3.py
  python models/transformer_baseline_v3.py --epochs 50 --ss-max 0.5 --lam-grad 1.0 --lam-fft 0.1
  python models/transformer_baseline_v3.py --eval-only
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import NamedTuple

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


# ── Dataset (identical to v1) ─────────────────────────────────────────────────

class TyphoonWindow(NamedTuple):
    images_in:    torch.Tensor   # (T_in, 1, H, W)
    meta_in:      torch.Tensor   # (T_in, 4)  normalised
    image_tgt:    torch.Tensor   # (1, H, W)
    meta_tgt_abs: torch.Tensor   # (2,)  absolute normalised (lat, lon)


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
    """
    Cuboid 3-D local self-attention with optional cyclic-shift (Swin-3D style).

    When shift=True:
      1. Roll x by (-st, -sh, -sw) along (T, H, W) dims
      2. Partition into cuboids and run MHA with a pre-computed mask that
         blocks cross-boundary token pairs (keeps local semantics intact)
      3. Roll output back by (+st, +sh, +sw)
    """

    def __init__(
        self,
        dim: int,
        t_win: int,
        h_win: int,
        w_win: int,
        n_heads: int,
        shift: bool = False,
        dropout: float = 0.0,
    ):
        super().__init__()
        assert dim % n_heads == 0
        self.t_win   = t_win; self.h_win = h_win; self.w_win = w_win
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.scale    = self.head_dim ** -0.5
        self.shift    = shift
        self.qkv  = nn.Linear(dim, 3 * dim, bias=False)
        self.proj = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)

        n_bias = (2 * t_win - 1) * (2 * h_win - 1) * (2 * w_win - 1)
        self.rel_bias = nn.Parameter(torch.zeros(n_bias, n_heads))
        nn.init.trunc_normal_(self.rel_bias, std=0.02)
        self._register_rel_index(t_win, h_win, w_win)

        if shift:
            self.st = t_win // 2
            self.sh = h_win // 2
            self.sw = w_win // 2
            self._build_shift_mask(t_win, h_win, w_win)
        else:
            self.st = self.sh = self.sw = 0

    # ── helpers ───────────────────────────────────────────────────────────────

    def _register_rel_index(self, wt: int, wh: int, ww: int) -> None:
        ct = torch.arange(wt); ch = torch.arange(wh); cw = torch.arange(ww)
        grid = torch.stack(torch.meshgrid(ct, ch, cw, indexing="ij")).flatten(1)  # (3, N)
        rel  = grid[:, :, None] - grid[:, None, :]
        rel[0] += wt - 1; rel[1] += wh - 1; rel[2] += ww - 1
        idx = rel[0] * (2 * wh - 1) * (2 * ww - 1) + rel[1] * (2 * ww - 1) + rel[2]
        self.register_buffer("rel_idx", idx)

    def _build_shift_mask(self, wt: int, wh: int, ww: int) -> None:
        """
        Compute an additive attention mask for shifted-window attention.
        Tokens in the same "valid" local window get mask=0; tokens that
        wrap across the rolled boundary get mask=-100 (effectively -inf).

        The mask shape is (N_cub, wt*wh*ww, wt*wh*ww) where N_cub is the
        number of cuboids for a canonical (Tp, Hp, Wp) = (wt, wh, ww) tile.
        We compute it for a 2×2×2 tile (8 cuboids) and rely on broadcasting.

        Strategy: label each position in the tiled volume with a unique
        "segment id" that encodes which original (pre-roll) window it came
        from along each axis.  Two tokens in the same cuboid should attend
        only if all three segment ids match.
        """
        st = wt // 2; sh = wh // 2; sw = ww // 2
        # Use 2 tiles in each dim so every boundary appears at least once
        Tp = wt * 2; Hp = wh * 2; Wp = ww * 2

        # Assign segment id per axis (0 or 1) based on original position after roll
        def seg(size: int, win: int, shift: int) -> torch.Tensor:
            pos = (torch.arange(size) + shift) % size
            return (pos // win).long()   # 0 or 1 for 2-tile case

        seg_t = seg(Tp, wt, st).view(Tp, 1, 1).expand(Tp, Hp, Wp)
        seg_h = seg(Hp, wh, sh).view(1, Hp, 1).expand(Tp, Hp, Wp)
        seg_w = seg(Wp, ww, sw).view(1, 1, Wp).expand(Tp, Hp, Wp)

        # Combine into a single segment label
        seg_id = seg_t * 4 + seg_h * 2 + seg_w   # (Tp, Hp, Wp)

        # Partition into cuboids: (nt, wt, nh, wh, nw, ww) → (N_cub, N_tok)
        nt, nh, nw = Tp // wt, Hp // wh, Wp // ww
        N_cub = nt * nh * nw
        N_tok = wt * wh * ww
        seg_cub = (
            seg_id
            .view(nt, wt, nh, wh, nw, ww)
            .permute(0, 2, 4, 1, 3, 5)        # (nt, nh, nw, wt, wh, ww)
            .reshape(N_cub, N_tok)
        )

        # Mask: 0 where same segment, -100 where different
        same = (seg_cub.unsqueeze(2) == seg_cub.unsqueeze(1))  # (N_cub, N_tok, N_tok)
        mask = torch.zeros(N_cub, N_tok, N_tok)
        mask[~same] = -100.0
        # shape: (N_cub, 1, N_tok, N_tok) for broadcasting over heads
        self.register_buffer("shift_mask", mask.unsqueeze(1))

    # ── forward ───────────────────────────────────────────────────────────────

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, C, H, W)
        B, T, C, H, W = x.shape
        wt, wh, ww = self.t_win, self.h_win, self.w_win

        if self.shift:
            x = torch.roll(x, shifts=(-self.st, -self.sh, -self.sw), dims=(1, 3, 4))

        # Pad to multiple of window size
        pad_t = (wt - T % wt) % wt
        pad_h = (wh - H % wh) % wh
        pad_w = (ww - W % ww) % ww
        if pad_t or pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h, 0, 0, 0, pad_t))
        Tp, Hp, Wp = x.shape[1], x.shape[3], x.shape[4]
        nt, nh, nw = Tp // wt, Hp // wh, Wp // ww
        N_cub = wt * wh * ww
        BN    = B * nt * nh * nw

        # (B, T, C, H, W) → (BN, N_cub, C)
        x = x.permute(0, 1, 3, 4, 2).view(B, nt, wt, nh, wh, nw, ww, C)
        x = x.permute(0, 1, 3, 5, 2, 4, 6, 7).reshape(BN, N_cub, C)

        qkv = self.qkv(x).reshape(BN, N_cub, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(2)
        q = q.transpose(1, 2); k = k.transpose(1, 2); v = v.transpose(1, 2)
        # (BN, n_heads, N_cub, head_dim)

        attn = (q @ k.transpose(-2, -1)) * self.scale

        # Relative position bias: (1, n_heads, N_cub, N_cub)
        bias = self.rel_bias[self.rel_idx].permute(2, 0, 1).unsqueeze(0)
        attn = attn + bias

        # Shifted-window mask: (N_actual_cub, 1, N_cub, N_cub), broadcasted
        if self.shift:
            # self.shift_mask was built for a 2-tile volume; tile count may differ,
            # so we index modulo the pre-computed tile count.
            n_mask = self.shift_mask.shape[0]   # N_cub in the 2-tile mask
            cub_idx = torch.arange(nt * nh * nw, device=x.device) % n_mask
            # (BN, 1, N_cub, N_cub): repeat over B
            m = self.shift_mask[cub_idx].unsqueeze(0).expand(B, -1, -1, -1, -1)
            m = m.reshape(BN, 1, N_cub, N_cub)
            attn = attn + m

        attn = self.drop(attn.softmax(dim=-1))
        out  = (attn @ v).transpose(1, 2).reshape(BN, N_cub, C)
        out  = self.proj(out).view(B, nt, nh, nw, wt, wh, ww, C)
        out  = out.permute(0, 1, 4, 2, 5, 3, 6, 7).reshape(B, Tp, Hp, Wp, C)
        out  = out[:, :T, :H, :W, :].permute(0, 1, 4, 2, 3).contiguous()

        if self.shift:
            out = torch.roll(out, shifts=(self.st, self.sh, self.sw), dims=(1, 3, 4))

        return out


class FFN(nn.Module):
    def __init__(self, dim: int, expand: int = 4, dropout: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim * expand), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(dim * expand, dim), nn.Dropout(dropout),
        )
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        return x + self.net(x.reshape(-1, shape[-1])).reshape(shape)


class CuboidST_Block(nn.Module):
    def __init__(
        self,
        dim: int,
        t_win: int,
        h_win: int,
        w_win: int,
        n_heads: int,
        shift: bool = False,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.attn = CuboidAttention(dim, t_win, h_win, w_win, n_heads, shift, dropout)
        self.film = MetaFiLM(in_dim=2, feat_dim=dim)
        self.ffn  = FFN(dim, dropout=dropout)

    def forward(self, x: torch.Tensor, latlon: torch.Tensor) -> torch.Tensor:
        B, T, C, H, W = x.shape
        x_norm = self.norm(x.permute(0, 1, 3, 4, 2)).permute(0, 1, 4, 2, 3)
        x = x + self.attn(x_norm)
        gamma, beta = self.film(latlon.mean(dim=1))
        x = gamma.view(B, 1, C, 1, 1) * x + beta.view(B, 1, C, 1, 1)
        return self.ffn(x.permute(0, 1, 3, 4, 2)).permute(0, 1, 4, 2, 3)


# ── 6-block fixed pattern ─────────────────────────────────────────────────────

# (t_win, h_win, w_win, shift)
_BLOCK_PATTERNS = [
    dict(t_win=2, h_win=8,  w_win=8,  shift=False),  # 0: local
    dict(t_win=2, h_win=8,  w_win=8,  shift=True),   # 1: local + shift(1,4,4)
    dict(t_win=6, h_win=1,  w_win=1,  shift=False),  # 2: axial-T (full T=6)
    dict(t_win=1, h_win=8,  w_win=8,  shift=False),  # 3: axial-S (per frame)
    dict(t_win=3, h_win=16, w_win=16, shift=False),  # 4: large local
    dict(t_win=3, h_win=16, w_win=16, shift=True),   # 5: large + shift(1,8,8)
]


class TyphoonTransformer_v3(nn.Module):
    """
    6-block shift+axial cuboid transformer with anti-blur losses (v3).
    Architecture identical to v2; loss terms added in run_epoch.
    Scalar head predicts absolute normalised (lat, lon).
    """

    def __init__(
        self,
        img_hw: tuple[int, int] = (256, 256),
        dim: int       = 64,
        n_heads: int   = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv2d(1,      dim // 2, 3, stride=2, padding=1), nn.GELU(),
            nn.Conv2d(dim//2, dim,      3, stride=2, padding=1), nn.GELU(),
        )
        self.blocks = nn.ModuleList([
            CuboidST_Block(dim, n_heads=n_heads, dropout=dropout, **p)
            for p in _BLOCK_PATTERNS
        ])
        self.dec = nn.Sequential(
            nn.ConvTranspose2d(dim,      dim // 2, 4, stride=2, padding=1), nn.GELU(),
            nn.ConvTranspose2d(dim // 2, dim // 4, 4, stride=2, padding=1), nn.GELU(),
            nn.Conv2d(dim // 4, 1, 3, padding=1),
        )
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
        images_in: torch.Tensor,   # (B, T, 1, H, W)
        meta_in:   torch.Tensor,   # (B, T, 4)  normalised
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns pred_img (B,1,H,W) and pred_latlon_norm (B,2) absolute normalised."""
        B, T, _, H, W = images_in.shape
        latlon = meta_in[:, :, :2]
        feats  = torch.stack([self.enc(images_in[:, t]) for t in range(T)], dim=1)
        x = feats
        for blk in self.blocks:
            x = blk(x, latlon)
        last        = x[:, -1]
        pred_img    = self.dec(last)
        pred_latlon = self.scalar_head(last.mean(dim=(-2, -1)))
        return pred_img, pred_latlon


# ── Anti-blur loss helpers ────────────────────────────────────────────────────

def gradient_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """
    Spatial image gradient loss (first-order finite differences).
    Penalises suppression of edges and fine textures that MSE alone ignores.

    pred, target: (B, 1, H, W)
    Returns scalar — sum of MSE on x-gradients and y-gradients.
    """
    dx_p = pred[:, :, :, 1:] - pred[:, :, :, :-1]    # (B,1,H,W-1)
    dy_p = pred[:, :, 1:, :] - pred[:, :, :-1, :]    # (B,1,H-1,W)
    dx_t = target[:, :, :, 1:] - target[:, :, :, :-1]
    dy_t = target[:, :, 1:, :] - target[:, :, :-1, :]
    return F.mse_loss(dx_p, dx_t) + F.mse_loss(dy_p, dy_t)


def fft_magnitude_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """
    Fourier magnitude spectrum loss (ortho-normalised 2-D rfft).
    Penalises mismatches in spatial frequency content at all scales,
    directly counteracting the high-frequency suppression from MSE training.

    pred, target: (B, 1, H, W)
    ortho normalisation keeps the scale comparable to pixel-space MSE.
    Returns scalar MSE between magnitude spectra.
    """
    mag_p = torch.abs(torch.fft.rfft2(pred,   norm="ortho"))
    mag_t = torch.abs(torch.fft.rfft2(target, norm="ortho"))
    return F.mse_loss(mag_p, mag_t)


# ── Scheduled-sampling training loop ─────────────────────────────────────────

def run_epoch(
    model: TyphoonTransformer_v3,
    loader: DataLoader,
    optimiser: torch.optim.Optimizer | None,
    device: torch.device,
    lam: float,
    lam_grad: float = 0.0,
    lam_fft: float  = 0.0,
    ss_prob: float  = 0.0,
    desc: str = "",
) -> dict[str, float]:
    training = optimiser is not None
    model.train(training)
    mse = nn.MSELoss()
    tot = img_tot = meta_tot = grad_tot = fft_tot = 0.0

    pbar = _pbar(loader, desc=desc, leave=False,
                 bar_format="{l_bar}{bar:24}{r_bar}")

    with torch.set_grad_enabled(training):
        for batch in pbar:
            imgs_in  = batch.images_in.to(device)
            meta_in  = batch.meta_in.to(device)
            img_tgt  = batch.image_tgt.to(device)
            meta_tgt = batch.meta_tgt_abs.to(device)

            if training and ss_prob > 0.0:
                B, T, C, H, W = imgs_in.shape
                imgs_ss = imgs_in.clone()
                with torch.no_grad():
                    for t in range(1, T):
                        mask = torch.rand(B, device=device) < ss_prob
                        if not mask.any():
                            continue
                        pad_len     = T - t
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
            l_img  = mse(pred_img,    img_tgt)
            l_meta = mse(pred_latlon, meta_tgt)
            l_grad = gradient_loss(pred_img, img_tgt)     if lam_grad > 0 else pred_img.new_tensor(0.)
            l_fft  = fft_magnitude_loss(pred_img, img_tgt) if lam_fft  > 0 else pred_img.new_tensor(0.)
            loss   = l_img + lam * l_meta + lam_grad * l_grad + lam_fft * l_fft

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
                tot       += loss.item()    * n
                img_tot   += l_img.item()   * n
                meta_tot  += l_meta.item()  * n
                grad_tot  += l_grad.item()  * n
                fft_tot   += l_fft.item()   * n

            if hasattr(pbar, "set_postfix"):
                pbar.set_postfix(loss=f"{loss.item():.4f}", ss=f"{ss_prob:.2f}")

    N = len(loader.dataset)
    return {
        "loss": tot / N, "img": img_tot / N, "meta": meta_tot / N,
        "grad": grad_tot / N, "fft": fft_tot / N,
    }


@torch.no_grad()
def evaluate_samples(model: TyphoonTransformer_v3, val_ds, device, n: int = 5) -> None:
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


# ── CLI ───────────────────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="transformer_baseline_v3",
        description="Cuboid Transformer v3: anti-blur gradient + FFT magnitude loss.",
    )
    p.add_argument("--benchmark-dir", type=Path,
                   default=PROJECT_ROOT / "data" / "benchmark" / "typhoon_prediction")
    p.add_argument("--epochs",     type=int,   default=50)
    p.add_argument("--batch-size", type=int,   default=4)
    p.add_argument("--lr",         type=float, default=5e-4)
    p.add_argument("--lam",        type=float, default=1.0,
                   help="weight for lat/lon MSE loss (default 1.0)")
    p.add_argument("--lam-grad",   type=float, default=1.0,
                   help="weight for spatial gradient loss (default 1.0)")
    p.add_argument("--lam-fft",    type=float, default=0.1,
                   help="weight for FFT magnitude loss (default 0.1)")
    p.add_argument("--dim",        type=int,   default=64)
    p.add_argument("--n-heads",    type=int,   default=4)
    p.add_argument("--ss-max",     type=float, default=0.5)
    p.add_argument("--ckpt-dir",   type=Path,
                   default=PROJECT_ROOT / "models" / "checkpoints")
    p.add_argument("--eval-only",  action="store_true")
    p.add_argument("--device",     default="auto")
    return p


def resolve_device(arg: str) -> torch.device:
    if arg == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        try:
            if torch.backends.mps.is_available():
                return torch.device("mps")
        except AttributeError:
            pass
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

    model = TyphoonTransformer_v3(
        img_hw  = (256, 256),
        dim     = args.dim,
        n_heads = args.n_heads,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Parameters: {n_params:,}")
    print(f"Loss weights: lam={args.lam}  lam_grad={args.lam_grad}  lam_fft={args.lam_fft}")
    print("Block pattern:")
    for i, p in enumerate(_BLOCK_PATTERNS):
        tag = "+shift" if p["shift"] else "      "
        print(f"  Block {i}: ({p['t_win']},{p['h_win']},{p['w_win']}) {tag}")

    ckpt_dir  = args.ckpt_dir
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / "transformer_v3_best.pt"

    if args.eval_only:
        if not ckpt_path.exists():
            print(f"No checkpoint at {ckpt_path}"); sys.exit(1)
        model.load_state_dict(torch.load(ckpt_path, map_location=device))
        m = run_epoch(model, val_loader, None, device, args.lam,
                      lam_grad=args.lam_grad, lam_fft=args.lam_fft)
        print(f"Val  loss={m['loss']:.4f}  img={m['img']:.4f}  meta={m['meta']:.4f}  "
              f"grad={m['grad']:.4f}  fft={m['fft']:.4f}")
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
    hdr = (f"\n{'Epoch':>5}  {'tr_loss':>8}  {'tr_img':>7}  {'tr_grad':>7}  {'tr_fft':>6}  "
           f"{'val_loss':>8}  {'val_img':>7}  {'val_grad':>7}  {'val_fft':>6}  "
           f"{'lr':>8}  {'ss_p':>5}  {'ep_time':>8}  {'ETA':>9}")
    print(hdr)
    print("─" * 130)

    epoch_times: list[float] = []
    t_train_start = time.time()

    for epoch in range(1, args.epochs + 1):
        ss_prob = args.ss_max * (epoch - 1) / max(1, args.epochs - 1)

        t0 = time.time()
        tr = run_epoch(model, train_loader, optimiser, device, args.lam,
                       lam_grad=args.lam_grad, lam_fft=args.lam_fft,
                       ss_prob=ss_prob, desc=f"Ep {epoch}/{args.epochs} train")
        va = run_epoch(model, val_loader,   None,      device, args.lam,
                       lam_grad=args.lam_grad, lam_fft=args.lam_fft,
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
        print(f"{epoch:>5}  {tr['loss']:>8.4f}  {tr['img']:>7.4f}  {tr['grad']:>7.4f}  {tr['fft']:>6.4f}  "
              f"{va['loss']:>8.4f}  {va['img']:>7.4f}  {va['grad']:>7.4f}  {va['fft']:>6.4f}  "
              f"{lr:>8.2e}  {ss_prob:>5.2f}  {_fmt_duration(ep_secs):>8}  "
              f"{_fmt_duration(eta_secs):>9}{mark}")

    total_secs = time.time() - t_train_start
    print(f"\nBest val loss: {best_val:.4f}  (checkpoint: {ckpt_path})")
    print(f"Total training time: {_fmt_duration(total_secs)}")
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    evaluate_samples(model, val_ds, device)


if __name__ == "__main__":
    main()
