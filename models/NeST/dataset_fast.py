"""
NeST dataset that reads pre-encoded node + macro features instead of raw images.

Drops both NodeEncoder and MacroEncoder from the training loop entirely.
Pre-build with:
  encode_node_features.py  → node_features.zarr
  encode_macro_features.py → macro_features.zarr

Each sample:
  node_in     (T_in,  d, 256, 256)    pre-encoded node features (fp16→fp32)
  macro_in    (T_in,  c_mac, 64, 64)  pre-encoded macro features (fp16→fp32)
  macro_tgt   (T_pred, c_mac, 64, 64) pre-encoded macro features for target frames
  images_in   (T_in,  1, 256, 256)    raw images (kept for potential debug / vis)
  meta_in     (T_in,  4)
  images_tgt  (T_pred, 1, 256, 256)
  meta_tgt_abs (T_pred, 2)
"""

from __future__ import annotations

from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from models.NeST.dataset import BT_MEAN, BT_STD, META_MEAN, META_STD


class TyphoonSampleFast(NamedTuple):
    node_in:      torch.Tensor   # (T_in,  d, 256, 256)
    macro_in:     torch.Tensor   # (T_in,  c_mac, 64, 64)
    macro_tgt:    torch.Tensor   # (T_pred, c_mac, 64, 64)
    images_in:    torch.Tensor   # (T_in,  1, 256, 256)
    meta_in:      torch.Tensor   # (T_in,  4)
    images_tgt:   torch.Tensor   # (T_pred, 1, 256, 256)
    meta_tgt_abs: torch.Tensor   # (T_pred, 2)


class TyphoonNeSTFast(Dataset):
    """
    Reads pre-encoded node features (node_features.zarr) and macro features
    (macro_features.zarr) — both chunk=1, fp16 — skipping both encoders in
    the training loop.
    """

    def __init__(
        self,
        meta_df:           pd.DataFrame,
        images_zarr_path:  Path,
        node_zarr_path:    Path,
        macro_zarr_path:   Path,
        t_in:              int = 6,
        t_pred:            int = 12,
        typhoon_ids:       list[str] | None = None,
    ):
        import zarr as _zarr
        self.img_zarr   = _zarr.open(str(images_zarr_path),  mode="r")
        self.node_zarr  = _zarr.open(str(node_zarr_path),    mode="r")
        self.macro_zarr = _zarr.open(str(macro_zarr_path),   mode="r")
        self.t_in      = t_in
        self.t_pred    = t_pred
        window_len     = t_in + t_pred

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

    def _read_img(self, fi: int) -> np.ndarray:
        raw = np.asarray(self.img_zarr[fi, 0], dtype=np.float32)
        return (raw[None] - BT_MEAN) / BT_STD                     # (1, 256, 256)

    def _read_node(self, fi: int) -> np.ndarray:
        return np.asarray(self.node_zarr[fi], dtype=np.float32)   # (d, 256, 256)

    def _read_macro(self, fi: int) -> np.ndarray:
        return np.asarray(self.macro_zarr[fi], dtype=np.float32)  # (c_mac, 64, 64)

    def _read_meta(self, fi: int) -> np.ndarray:
        r = self._meta.loc[fi]
        return np.array([r["lat"], r["lon"], r["pressure"], r["wind"]], dtype=np.float32)

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, idx: int) -> TyphoonSampleFast:
        idxs   = self.windows[idx]
        in_fi  = idxs[:self.t_in]
        tgt_fi = idxs[self.t_in:]

        node_in   = np.stack([self._read_node(i)  for i in in_fi],  axis=0)
        macro_in  = np.stack([self._read_macro(i) for i in in_fi],  axis=0)
        macro_tgt = np.stack([self._read_macro(i) for i in tgt_fi], axis=0)
        imgs_in   = np.stack([self._read_img(i)   for i in in_fi],  axis=0)
        meta_in   = np.stack([self._read_meta(i)  for i in in_fi],  axis=0)
        meta_in_norm = (meta_in - META_MEAN) / META_STD

        imgs_tgt     = np.stack([self._read_img(i)  for i in tgt_fi], axis=0)
        meta_tgt     = np.stack([self._read_meta(i) for i in tgt_fi], axis=0)
        meta_tgt_abs = (meta_tgt[:, :2] - META_MEAN[:2]) / META_STD[:2]

        return TyphoonSampleFast(
            node_in      = torch.from_numpy(node_in),
            macro_in     = torch.from_numpy(macro_in),
            macro_tgt    = torch.from_numpy(macro_tgt),
            images_in    = torch.from_numpy(imgs_in),
            meta_in      = torch.from_numpy(meta_in_norm),
            images_tgt   = torch.from_numpy(imgs_tgt),
            meta_tgt_abs = torch.from_numpy(meta_tgt_abs),
        )


def make_splits_fast(
    meta_df:           pd.DataFrame,
    images_zarr_path:  Path,
    node_zarr_path:    Path,
    macro_zarr_path:   Path,
    t_in:              int   = 6,
    t_pred:            int   = 12,
    val_ratio:         float = 0.15,
    seed:              int   = 42,
) -> tuple[TyphoonNeSTFast, TyphoonNeSTFast]:
    all_ids = sorted(meta_df["typhoon_id"].unique())
    rng = np.random.default_rng(seed)
    rng.shuffle(all_ids)
    n_val     = max(1, int(len(all_ids) * val_ratio))
    val_ids   = list(all_ids[:n_val])
    train_ids = list(all_ids[n_val:])
    train_ds  = TyphoonNeSTFast(meta_df, images_zarr_path, node_zarr_path, macro_zarr_path,
                                t_in, t_pred, train_ids)
    val_ds    = TyphoonNeSTFast(meta_df, images_zarr_path, node_zarr_path, macro_zarr_path,
                                t_in, t_pred, val_ids)
    return train_ds, val_ds
