"""
Crop modes for converting raw satellite frames to output patches.

Three modes
-----------
typhoon  -- use the typhoon-centered crop already baked into Digital Typhoon.
            The image is already centered; just resize to the target HxW.
region   -- crop to one of several pre-defined continental / oceanic tiles.
            Raises CoverageError if the frame does not cover the target region.
global   -- keep the full global view (only applicable to fixed-grid datasets).
            Raises CoverageError if the dataset is not global.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.ndimage import zoom


class CoverageError(Exception):
    """Raised when a frame does not cover the requested region."""


CropMode = Literal["typhoon", "region", "global"]

# Pre-defined region tiles: (name, lat_min, lat_max, lon_min, lon_max)
# Coordinates are approximate; downstream pipelines should refine as needed.
REGIONS: dict[str, tuple[float, float, float, float]] = {
    "west_pacific":     (0,   50,  100, 180),
    "east_pacific":     (0,   50,  180, 260),
    "north_atlantic":   (5,   60,  260, 360),
    "indian_ocean":     (-30, 30,   40, 110),
    "south_pacific":    (-50,  0,  150, 230),
    "east_asia":        (15,  55,  100, 150),
    "southeast_asia":   (-10, 30,   95, 145),
    "australia":        (-45,  0,  110, 160),
}


@dataclass
class CropResult:
    image: np.ndarray          # (H, W) float32
    mode: CropMode
    region: str | None         # None for typhoon / global mode
    # pixel-space bounding box within the original image (row_min, row_max, col_min, col_max)
    src_bbox: tuple[int, int, int, int] | None


def _resize(img: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    """Bilinear resize via scipy zoom."""
    if img.shape == (target_h, target_w):
        return img
    zy = target_h / img.shape[0]
    zx = target_w / img.shape[1]
    return zoom(img, (zy, zx), order=1).astype(np.float32)


# ── Typhoon mode ─────────────────────────────────────────────────────────────

def crop_typhoon(
    image: np.ndarray,
    target_h: int,
    target_w: int,
) -> CropResult:
    """
    The Digital Typhoon image is already typhoon-centered.
    Just resize to (target_h, target_w).
    """
    out = _resize(image, target_h, target_w)
    return CropResult(
        image=out,
        mode="typhoon",
        region=None,
        src_bbox=(0, image.shape[0], 0, image.shape[1]),
    )


# ── Region mode ──────────────────────────────────────────────────────────────

def _frame_latlon_bounds(
    center_lat: float,
    center_lon: float,
    image_h: int,
    image_w: int,
    resolution_km: float,
) -> tuple[float, float, float, float]:
    """
    Compute the geographic bounding box of a typhoon-centered image.
    Returns (lat_min, lat_max, lon_min, lon_max).
    """
    half_h_deg = (image_h / 2) * resolution_km / 111.0
    half_w_deg = (image_w / 2) * resolution_km / (111.0 * np.cos(np.radians(center_lat)) + 1e-6)
    return (
        center_lat - half_h_deg,
        center_lat + half_h_deg,
        center_lon - half_w_deg,
        center_lon + half_w_deg,
    )


def crop_region(
    image: np.ndarray,
    center_lat: float,
    center_lon: float,
    region: str,
    target_h: int,
    target_w: int,
    src_resolution_km: float = 5.0,
) -> CropResult:
    """
    Crop the image to a pre-defined geographic region tile.

    Raises CoverageError if the frame does not intersect the target region.
    """
    if region not in REGIONS:
        raise ValueError(
            f"Unknown region '{region}'. Available: {list(REGIONS.keys())}"
        )

    r_lat_min, r_lat_max, r_lon_min, r_lon_max = REGIONS[region]

    img_lat_min, img_lat_max, img_lon_min, img_lon_max = _frame_latlon_bounds(
        center_lat, center_lon, image.shape[0], image.shape[1], src_resolution_km
    )

    # Check intersection
    if img_lat_max < r_lat_min or img_lat_min > r_lat_max:
        raise CoverageError(
            f"Frame centered at ({center_lat:.1f}N, {center_lon:.1f}E) "
            f"does not cover region '{region}' "
            f"(lat {r_lat_min}–{r_lat_max}, lon {r_lon_min}–{r_lon_max})."
        )
    if img_lon_max < r_lon_min or img_lon_min > r_lon_max:
        raise CoverageError(
            f"Frame centered at ({center_lat:.1f}N, {center_lon:.1f}E) "
            f"does not cover region '{region}' "
            f"(lat {r_lat_min}–{r_lat_max}, lon {r_lon_min}–{r_lon_max})."
        )

    # Compute pixel slice of intersection
    h, w = image.shape
    lat_span = img_lat_max - img_lat_min
    lon_span = img_lon_max - img_lon_min

    row_min = int(max(0, (img_lat_max - r_lat_max) / lat_span * h))
    row_max = int(min(h, (img_lat_max - r_lat_min) / lat_span * h))
    col_min = int(max(0, (r_lon_min - img_lon_min) / lon_span * w))
    col_max = int(min(w, (r_lon_max - img_lon_min) / lon_span * w))

    if row_max <= row_min or col_max <= col_min:
        raise CoverageError(
            f"Intersection with region '{region}' is too small to crop."
        )

    patch = image[row_min:row_max, col_min:col_max]
    out = _resize(patch, target_h, target_w)

    return CropResult(
        image=out,
        mode="region",
        region=region,
        src_bbox=(row_min, row_max, col_min, col_max),
    )


# ── Global mode ──────────────────────────────────────────────────────────────

def crop_global(
    image: np.ndarray,
    target_h: int,
    target_w: int,
    dataset_name: str = "unknown",
) -> CropResult:
    """
    Pass through the full image as a global view.
    Only valid for fixed-grid global datasets (e.g. GOES full-disk, FY-4A full-disk).
    Raises CoverageError for typhoon-centered datasets.
    """
    TYPHOON_CENTERED = {"digital_typhoon"}
    if dataset_name.lower() in TYPHOON_CENTERED:
        raise CoverageError(
            f"Dataset '{dataset_name}' provides typhoon-centered crops, not global coverage. "
            "Use --crop-mode typhoon or --crop-mode region instead."
        )
    out = _resize(image, target_h, target_w)
    return CropResult(
        image=out,
        mode="global",
        region=None,
        src_bbox=(0, image.shape[0], 0, image.shape[1]),
    )


# ── Dispatch ─────────────────────────────────────────────────────────────────

def apply_crop(
    image: np.ndarray,
    mode: CropMode,
    target_h: int,
    target_w: int,
    *,
    center_lat: float = 0.0,
    center_lon: float = 0.0,
    region: str | None = None,
    dataset_name: str = "unknown",
    src_resolution_km: float = 5.0,
) -> CropResult:
    if mode == "typhoon":
        return crop_typhoon(image, target_h, target_w)
    elif mode == "region":
        if region is None:
            raise ValueError("--region must be specified when --crop-mode region")
        return crop_region(
            image, center_lat, center_lon, region,
            target_h, target_w, src_resolution_km
        )
    elif mode == "global":
        return crop_global(image, target_h, target_w, dataset_name)
    else:
        raise ValueError(f"Unknown crop mode: {mode!r}")
