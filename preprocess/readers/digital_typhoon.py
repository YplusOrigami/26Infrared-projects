"""
Reader for Digital Typhoon Dataset (V1/V2, Western Pacific).

Directory layout expected:
  <raw_dir>/WP/
    aux_data.csv
    image/<typhoon_id>/<timestamp>-<id>-<sat>-<ch>.h5
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import pandas as pd


@dataclass
class DigitalTyphoonFrame:
    typhoon_id: str
    timestamp: pd.Timestamp       # UTC
    lat: float                     # typhoon center latitude
    lon: float                     # typhoon center longitude
    pressure: float                # central pressure (hPa)
    wind: float                    # max wind speed (kt)
    grade: int                     # intensity grade (2–7)
    image: np.ndarray              # (H, W) float32 brightness temperature (K)
    interpolated: bool             # True if position was linearly interpolated
    image_path: Path


# Coverage of the WP dataset (approximate bounding box in degrees)
WP_LAT_MIN, WP_LAT_MAX = 0.0, 70.0
WP_LON_MIN, WP_LON_MAX = 90.0, 195.0


def detect(raw_dir: Path) -> bool:
    """Return True if raw_dir looks like a Digital Typhoon dataset."""
    return (raw_dir / "WP" / "aux_data.csv").exists()


def load_metadata(raw_dir: Path) -> pd.DataFrame:
    """
    Load aux_data.csv and return a DataFrame with a proper DatetimeIndex.

    Columns retained: id, year, month, day, hour, grade, lat, lng,
                      pressure, wind, intp, image_path (absolute Path)
    """
    csv_path = raw_dir / "WP" / "aux_data.csv"
    df = pd.read_csv(csv_path, dtype={"id": str})

    df["timestamp"] = pd.to_datetime(
        df[["year", "month", "day", "hour"]].rename(
            columns={"hour": "hour"}
        ).assign(minute=0, second=0)
    )

    image_root = raw_dir / "WP" / "image"
    df["abs_image_path"] = df.apply(
        lambda r: image_root / str(r["id"]) / r["image_path"], axis=1
    )

    df = df.rename(columns={"lng": "lon", "intp": "interpolated"})
    df["interpolated"] = df["interpolated"].astype(bool)

    keep = ["id", "timestamp", "lat", "lon", "pressure", "wind",
            "grade", "interpolated", "abs_image_path"]
    return df[keep].reset_index(drop=True)


def load_image(h5_path: Path) -> np.ndarray:
    """Read a single .h5 frame and return float32 array (H, W)."""
    with h5py.File(h5_path, "r") as f:
        img = f["Infrared"][()].astype(np.float32)
    return img


def iter_frames(raw_dir: Path, typhoon_ids: list[str] | None = None):
    """
    Yield DigitalTyphoonFrame objects in chronological order.

    Parameters
    ----------
    typhoon_ids : list of str, optional
        If given, only yield frames belonging to these typhoon IDs.
    """
    meta = load_metadata(raw_dir)
    if typhoon_ids is not None:
        meta = meta[meta["id"].isin(typhoon_ids)]

    for _, row in meta.iterrows():
        h5_path = row["abs_image_path"]
        if not h5_path.exists():
            continue
        image = load_image(h5_path)
        yield DigitalTyphoonFrame(
            typhoon_id=row["id"],
            timestamp=row["timestamp"],
            lat=float(row["lat"]),
            lon=float(row["lon"]),
            pressure=float(row["pressure"]),
            wind=float(row["wind"]),
            grade=int(row["grade"]),
            image=image,
            interpolated=bool(row["interpolated"]),
            image_path=h5_path,
        )
