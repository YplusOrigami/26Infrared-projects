"""
NeST-Lite dataset — reads pre-encoded 64×64 latent features from encoded.zarr.

Instead of loading raw 256×256 images and running MacroEncoder on every batch,
this dataset returns pre-computed latent tensors directly.

Each sample:
  feats_in     (T_in,  C, 64, 64)  encoded input latents
  feats_tgt    (T_pred,C, 64, 64)  encoded target latents (for loss)
  meta_tgt_abs (T_pred, 2)          normalised (lat, lon) targets
"""

from __future__ import annotations

from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from models.NeST.dataset import (
    LAT_MEAN, LAT_STD, LON_MEAN, LON_STD,
    META_MEAN, META_STD,
)


class TyphoonSampleLite(NamedTuple):
    feats_in:     torch.Tensor   # (T_in,  C, 64, 64)  pre-encoded latents
    feats_tgt:    torch.Tensor   # (T_pred,C, 64, 64)  pre-encoded latents
    meta_tgt_abs: torch.Tensor   # (T_pred, 2)          normalised lat/lon


class TyphoonNeSTLite(Dataset):
    """
    Sliding-window dataset over pre-encoded latent features.

    Parameters
    ----------
    meta_df : pd.DataFrame
        Metadata with columns: typhoon_id, frame_idx, lat, lon.
    encoded_zarr_path : Path
        Path to encoded.zarr, shape (N_total, C, 64, 64).
    t_in : int
    t_pred : int
    typhoon_ids : list[str] | None
    """

    def __init__(
        self,
        meta_df:           pd.DataFrame,
        encoded_zarr_path: Path,
        t_in:              int = 6,
        t_pred:            int = 12,
        typhoon_ids:       list[str] | None = None,
    ):
        import zarr as _zarr
        self._zarr  = _zarr.open(str(encoded_zarr_path), mode="r")
        self.t_in   = t_in
        self.t_pred = t_pred
        window_len  = t_in + t_pred

        ids = typhoon_ids if typhoon_ids is not None \
              else meta_df["typhoon_id"].unique().tolist()

        self.windows: list[list[int]] = []
        for tid in ids:
            grp = meta_df[meta_df["typhoon_id"] == tid].sort_values("frame_idx")
            fi  = grp["frame_idx"].tolist()
            if len(fi) < window_len:
                continue
            for start in range(len(fi) - window_len + 1):
                self.windows.append(fi[start : start + window_len])

        self._meta = meta_df.set_index("frame_idx")

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, idx: int) -> TyphoonSampleLite:
        idxs   = self.windows[idx]
        in_fi  = idxs[:self.t_in]
        tgt_fi = idxs[self.t_in:]

        # Load pre-encoded latent features
        feats_in  = np.stack([self._zarr[i] for i in in_fi],  axis=0)
        feats_tgt = np.stack([self._zarr[i] for i in tgt_fi], axis=0)

        # Target lat/lon (normalised)
        meta_tgt = np.stack([
            np.array([self._meta.loc[i, "lat"], self._meta.loc[i, "lon"]], dtype=np.float32)
            for i in tgt_fi
        ])                                                              # (T_pred, 2)
        meta_tgt_abs = (meta_tgt - META_MEAN[:2]) / META_STD[:2]       # normalised

        return TyphoonSampleLite(
            feats_in     = torch.from_numpy(feats_in),
            feats_tgt    = torch.from_numpy(feats_tgt),
            meta_tgt_abs = torch.from_numpy(meta_tgt_abs),
        )


def make_splits_lite(
    meta_df:           pd.DataFrame,
    encoded_zarr_path: Path,
    t_in:              int   = 6,
    t_pred:            int   = 12,
    val_ratio:         float = 0.15,
    seed:              int   = 42,
) -> tuple[TyphoonNeSTLite, TyphoonNeSTLite]:
    """Split by typhoon ID — same strategy as the original make_splits."""
    all_ids = sorted(meta_df["typhoon_id"].unique())
    rng = np.random.default_rng(seed)
    rng.shuffle(all_ids)
    n_val     = max(1, int(len(all_ids) * val_ratio))
    val_ids   = list(all_ids[:n_val])
    train_ids = list(all_ids[n_val:])
    train_ds  = TyphoonNeSTLite(meta_df, encoded_zarr_path, t_in, t_pred, train_ids)
    val_ds    = TyphoonNeSTLite(meta_df, encoded_zarr_path, t_in, t_pred, val_ids)
    return train_ds, val_ds
