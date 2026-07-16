"""
Spatial and temporal resampling utilities.

Spatial presets (image size in pixels)
---------------------------------------
native  -- keep original resolution (no resize, handled by crop_modes)
256     -- 256×256
128     -- 128×128
64      -- 64×64  (fast prototyping)

Temporal presets (hours between frames)
-----------------------------------------
native  -- keep original cadence (1 h for Digital Typhoon)
1h      -- 1-hourly  (= native for DT; upsample via linear interpolation for coarser sources)
3h      -- 3-hourly  (downsample: average 3 consecutive native frames)
6h      -- 6-hourly  (downsample: average 6 consecutive native frames)

For upsampling (source cadence > target), frames are linearly interpolated.
For downsampling (source cadence < target), frames are averaged within each window.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd


# ── Spatial presets ──────────────────────────────────────────────────────────

SPATIAL_PRESETS: dict[str, tuple[int, int]] = {
    "native": (-1, -1),   # sentinel: caller should use image's own shape
    "256":    (256, 256),
    "128":    (128, 128),
    "64":     (64, 64),
}


def spatial_hw(preset: str, native_h: int, native_w: int) -> tuple[int, int]:
    """Return (H, W) for a spatial preset, resolving 'native' to the actual shape."""
    if preset not in SPATIAL_PRESETS:
        raise ValueError(
            f"Unknown spatial preset '{preset}'. "
            f"Available: {list(SPATIAL_PRESETS.keys())}"
        )
    h, w = SPATIAL_PRESETS[preset]
    if h == -1:
        return native_h, native_w
    return h, w


# ── Temporal presets ─────────────────────────────────────────────────────────

TEMPORAL_PRESETS: dict[str, float] = {
    "native": -1.0,   # sentinel
    "1h":     1.0,
    "3h":     3.0,
    "6h":     6.0,
}


@dataclass
class TemporalBin:
    """A group of raw frames that map to one output timestep."""
    target_time: pd.Timestamp
    frames: list          # list of (timestamp, image, meta_dict) tuples


def build_temporal_bins(
    timestamps: Sequence[pd.Timestamp],
    target_interval_h: float,
    src_interval_h: float,
) -> list[list[int]]:
    """
    Group frame indices into temporal bins for the target cadence.

    Returns list of bins; each bin is a list of frame indices that fall
    within one target-cadence window.
    """
    if len(timestamps) == 0:
        return []

    t0 = timestamps[0]
    bins: list[list[int]] = []
    current_bin: list[int] = []
    bin_start = t0

    for i, ts in enumerate(timestamps):
        elapsed = (ts - bin_start).total_seconds() / 3600.0
        if elapsed < target_interval_h:
            current_bin.append(i)
        else:
            if current_bin:
                bins.append(current_bin)
            bin_start = ts
            current_bin = [i]

    if current_bin:
        bins.append(current_bin)

    return bins


def aggregate_images(images: list[np.ndarray], mode: str = "mean") -> np.ndarray:
    """
    Combine multiple frames into one output frame.

    mode: 'mean' for temporal averaging (downsampling),
          'interp' uses the first frame (caller handles linear interpolation separately).
    """
    if len(images) == 0:
        raise ValueError("No images to aggregate.")
    if len(images) == 1:
        return images[0]
    stack = np.stack(images, axis=0)   # (N, H, W)
    if mode == "mean":
        return stack.mean(axis=0).astype(np.float32)
    return images[0]


def interpolate_frames(
    t0: pd.Timestamp,
    img0: np.ndarray,
    t1: pd.Timestamp,
    img1: np.ndarray,
    target_times: list[pd.Timestamp],
) -> list[tuple[pd.Timestamp, np.ndarray]]:
    """
    Linearly interpolate between two frames to fill target_times.
    Used when upsampling (source cadence coarser than target cadence).
    """
    span = (t1 - t0).total_seconds()
    results = []
    for tt in target_times:
        alpha = (tt - t0).total_seconds() / span
        alpha = float(np.clip(alpha, 0.0, 1.0))
        img = ((1 - alpha) * img0 + alpha * img1).astype(np.float32)
        results.append((tt, img))
    return results


def resample_sequence(
    timestamps: list[pd.Timestamp],
    images: list[np.ndarray],
    src_interval_h: float,
    target_interval_h: float,
) -> tuple[list[pd.Timestamp], list[np.ndarray]]:
    """
    Resample a sequence of (timestamp, image) pairs to the target cadence.

    - Downsampling (target > src): average frames within each window.
    - Upsampling   (target < src): linear interpolation between adjacent frames.
    - Same cadence: return as-is.
    """
    if abs(target_interval_h - src_interval_h) < 1e-6:
        return timestamps, images

    out_times: list[pd.Timestamp] = []
    out_images: list[np.ndarray] = []

    if target_interval_h > src_interval_h:
        # Downsample: group into windows, take mean
        bins = build_temporal_bins(timestamps, target_interval_h, src_interval_h)
        for bin_indices in bins:
            bin_imgs = [images[i] for i in bin_indices]
            bin_ts = [timestamps[i] for i in bin_indices]
            out_images.append(aggregate_images(bin_imgs, mode="mean"))
            # Use the first timestamp in the bin as the bin label
            out_times.append(bin_ts[0])
    else:
        # Upsample: linear interpolation
        for i in range(len(timestamps) - 1):
            t0, t1 = timestamps[i], timestamps[i + 1]
            img0, img1 = images[i], images[i + 1]
            # Generate target timestamps in [t0, t1)
            n_steps = int(round((t1 - t0).total_seconds() / 3600.0 / target_interval_h))
            target_ts = [
                t0 + pd.Timedelta(hours=j * target_interval_h)
                for j in range(n_steps)
            ]
            interp = interpolate_frames(t0, img0, t1, img1, target_ts)
            for tt, img in interp:
                out_times.append(tt)
                out_images.append(img)
        # Append last frame
        out_times.append(timestamps[-1])
        out_images.append(images[-1])

    return out_times, out_images
