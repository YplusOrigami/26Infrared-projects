"""
Write processed frames to Zarr (images) + Parquet (metadata).

Output layout
-------------
processed/<dataset>/
    images.zarr/     -- array shape (N, 1, H, W), float32, chunked (chunk_t, 1, H, W)
    metadata.parquet -- one row per frame; frame_idx is the row number = Zarr axis-0 index
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

import numpy as np
import numcodecs
import pandas as pd
import zarr


# Default chunk size along the time axis.
# 20 frames covers one full input+output window (6-in + 12-out + margin).
DEFAULT_CHUNK_T = 20


def open_zarr_store(
    out_dir: Path,
    n_frames: int,
    height: int,
    width: int,
    chunk_t: int = DEFAULT_CHUNK_T,
    overwrite: bool = False,
) -> zarr.Array:
    """
    Open (or create) the images.zarr store (Zarr v2 compatible).

    Shape: (N, 1, H, W)  -- channel dim kept for future multi-band extension.
    """
    store_path = out_dir / "images.zarr"
    if overwrite and store_path.exists():
        import shutil
        shutil.rmtree(store_path)

    compressor = numcodecs.Blosc(cname="zstd", clevel=3, shuffle=numcodecs.Blosc.BITSHUFFLE)
    store = zarr.open(
        str(store_path),
        mode="w" if overwrite else "a",
        shape=(n_frames, 1, height, width),
        chunks=(chunk_t, 1, height, width),
        dtype="float32",
        compressor=compressor,
        zarr_format=2,
    )
    return store


def write_batch(
    zarr_store: zarr.Array,
    start_idx: int,
    images: list[np.ndarray],
) -> None:
    """Write a list of (H, W) float32 arrays into zarr at [start_idx:start_idx+N]."""
    if not images:
        return
    batch = np.stack(images, axis=0)[:, np.newaxis, :, :]  # (N, 1, H, W)
    zarr_store[start_idx : start_idx + len(images)] = batch


def write_metadata(out_dir: Path, records: list[dict]) -> None:
    """Write metadata rows to Parquet. frame_idx column = Zarr axis-0 index."""
    df = pd.DataFrame(records)
    df.to_parquet(out_dir / "metadata.parquet", index=False)


# ── Streaming writer (for large datasets) ────────────────────────────────────

class StreamingWriter:
    """
    Accumulate frames in memory and flush to Zarr+Parquet in chunks.

    Usage:
        writer = StreamingWriter(out_dir, height, width, total_frames)
        for frame, meta in pipeline:
            writer.add(frame, meta)
        writer.close()
    """

    def __init__(
        self,
        out_dir: Path,
        height: int,
        width: int,
        total_frames: int,
        chunk_t: int = DEFAULT_CHUNK_T,
        overwrite: bool = False,
    ):
        out_dir.mkdir(parents=True, exist_ok=True)
        self._store = open_zarr_store(
            out_dir, total_frames, height, width, chunk_t, overwrite
        )
        self._records: list[dict] = []
        self._image_buf: list[np.ndarray] = []
        self._frame_idx = 0
        self._out_dir = out_dir
        self._flush_size = chunk_t * 4   # flush every ~80 frames by default

    def add(self, image: np.ndarray, meta: dict) -> None:
        meta = dict(meta)
        meta["frame_idx"] = self._frame_idx
        self._image_buf.append(image)
        self._records.append(meta)
        self._frame_idx += 1
        if len(self._image_buf) >= self._flush_size:
            self._flush_images()

    def _flush_images(self) -> None:
        if not self._image_buf:
            return
        start = self._frame_idx - len(self._image_buf)
        write_batch(self._store, start, self._image_buf)
        self._image_buf.clear()

    def close(self) -> None:
        self._flush_images()
        write_metadata(self._out_dir, self._records)

    @property
    def frames_written(self) -> int:
        return self._frame_idx
