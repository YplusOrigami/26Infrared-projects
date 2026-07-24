"""
NeST dataset utilities for typhoon image + scalar sequence prediction.

Sliding window: T_in frames → T_pred frames (autoregressive target).
Each sample: (images_in, meta_in, images_tgt, meta_tgt_abs).

Normalisation:
  image  : (x - BT_MEAN) / BT_STD         valid range ≈ [-5, 3]
  lat    : (lat - LAT_MEAN) / LAT_STD
  lon    : (lon - LON_MEAN) / LON_STD
  pressure/wind are normalised for meta_in only (not used in macro guidance)
"""

from __future__ import annotations

from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

# ── Normalisation constants ───────────────────────────────────────────────────

BT_MEAN = 270.0   # K, brightness temperature mean over valid pixels
BT_STD  =  25.0   # K

# Scalar normalisation — computed from full training set
LAT_MEAN, LAT_STD   = 20.3,  10.6
LON_MEAN, LON_STD   = 143.0, 17.3
PRES_MEAN, PRES_STD = 975.0, 20.0
WIND_MEAN, WIND_STD =  35.0, 25.0

# META_MEAN / META_STD order: lat, lon, pressure, wind
META_MEAN = np.array([LAT_MEAN, LON_MEAN, PRES_MEAN, WIND_MEAN], dtype=np.float32)
META_STD  = np.array([LAT_STD,  LON_STD,  PRES_STD,  WIND_STD],  dtype=np.float32)


# ── Data structures ───────────────────────────────────────────────────────────

class TyphoonSample(NamedTuple):
    images_in:    torch.Tensor   # (T_in,  1, H, W)  normalised
    meta_in:      torch.Tensor   # (T_in,  4)         normalised [lat,lon,pres,wind]
    images_tgt:   torch.Tensor   # (T_pred,1, H, W)  normalised
    meta_tgt_abs: torch.Tensor   # (T_pred, 2)        normalised [lat, lon]


# ── Dataset ───────────────────────────────────────────────────────────────────

class TyphoonNeST(Dataset):
    """
    Builds sliding windows of length (t_in + t_pred) from each typhoon track.

    Parameters
    ----------
    meta_df : pd.DataFrame
        Metadata with columns: typhoon_id, frame_idx, lat, lon, pressure, wind.
    zarr_path : Path
        Path to images.zarr (shape N_total × 1 × 256 × 256, float32).
    t_in : int
        Number of input frames (default 6).
    t_pred : int
        Number of prediction frames (default 12).
    typhoon_ids : list[str] | None
        If given, only include these typhoon IDs (used for train/val split).
    """

    def __init__(
        self,
        meta_df:     pd.DataFrame,
        zarr_path:   Path,
        t_in:        int = 6,
        t_pred:      int = 12,
        typhoon_ids: list[str] | None = None,
    ):
        import zarr as _zarr
        self.zarr  = _zarr.open(str(zarr_path))
        self.t_in  = t_in
        self.t_pred = t_pred
        window_len  = t_in + t_pred

        ids = typhoon_ids if typhoon_ids is not None \
              else meta_df["typhoon_id"].unique().tolist()

        # Build sliding windows — no zero-frame filtering
        self.windows: list[list[int]] = []
        self._n_skipped = 0

        for tid in ids:
            grp = meta_df[meta_df["typhoon_id"] == tid].sort_values("frame_idx")
            fi  = grp["frame_idx"].tolist()
            if len(fi) < window_len:
                continue
            for start in range(len(fi) - window_len + 1):
                self.windows.append(fi[start : start + window_len])

        self._meta = meta_df.set_index("frame_idx")

    # ── helpers ───────────────────────────────────────────────────────────────

    def _read_img(self, fi: int) -> np.ndarray:
        """Read and normalise a single frame → shape (1, H, W) float32."""
        raw = np.asarray(self.zarr[fi, 0], dtype=np.float32)
        return (raw[None] - BT_MEAN) / BT_STD

    def _read_meta(self, fi: int) -> np.ndarray:
        """Return [lat, lon, pressure, wind] raw for frame fi."""
        r = self._meta.loc[fi]
        return np.array([r["lat"], r["lon"], r["pressure"], r["wind"]], dtype=np.float32)

    # ── Dataset interface ─────────────────────────────────────────────────────

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, idx: int) -> TyphoonSample:
        idxs   = self.windows[idx]
        in_fi  = idxs[:self.t_in]
        tgt_fi = idxs[self.t_in:]

        # Input frames
        imgs_in = np.stack([self._read_img(i) for i in in_fi],  axis=0)   # (T_in, 1, H, W)
        meta_in = np.stack([self._read_meta(i) for i in in_fi], axis=0)   # (T_in, 4)
        meta_in_norm = (meta_in - META_MEAN) / META_STD

        # Target frames
        imgs_tgt    = np.stack([self._read_img(i) for i in tgt_fi],  axis=0)  # (T_pred, 1, H, W)
        meta_tgt    = np.stack([self._read_meta(i) for i in tgt_fi], axis=0)  # (T_pred, 4)
        meta_tgt_abs = (meta_tgt[:, :2] - META_MEAN[:2]) / META_STD[:2]       # (T_pred, 2)

        return TyphoonSample(
            images_in    = torch.from_numpy(imgs_in),
            meta_in      = torch.from_numpy(meta_in_norm),
            images_tgt   = torch.from_numpy(imgs_tgt),
            meta_tgt_abs = torch.from_numpy(meta_tgt_abs),
        )


# ── Split helpers ─────────────────────────────────────────────────────────────

def make_splits(
    meta_df:   pd.DataFrame,
    zarr_path: Path,
    t_in:      int   = 6,
    t_pred:    int   = 12,
    val_ratio: float = 0.15,
    seed:      int   = 42,
) -> tuple[TyphoonNeST, TyphoonNeST]:
    """Split by typhoon ID (same strategy as existing baselines)."""
    all_ids = sorted(meta_df["typhoon_id"].unique())
    rng = np.random.default_rng(seed)
    rng.shuffle(all_ids)
    n_val     = max(1, int(len(all_ids) * val_ratio))
    val_ids   = all_ids[:n_val]
    train_ids = all_ids[n_val:]
    train_ds  = TyphoonNeST(meta_df, zarr_path, t_in, t_pred, train_ids)
    val_ds    = TyphoonNeST(meta_df, zarr_path, t_in, t_pred, val_ids)
    return train_ds, val_ds
