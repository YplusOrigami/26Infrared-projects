#!/usr/bin/env python3
"""
Quick test for the typhoon_trajectory pipeline.

Downloads a single Himawari-8 B13 full-disk frame at the peak intensity
moment of the most recent typhoon in the Digital Typhoon dataset (202225,
2022-12-11) and visualises:

  Panel 1 – Full-disk 1000×1000 brightness temperature (BT) with the
             complete typhoon track overlaid.
  Panel 2 – 200×200 crop centred on the typhoon at that moment.
  Panel 3 – BT time-series at the typhoon centre over the full track.
  Panel 4 – Pressure / grade timeline.

Usage
-----
  python preprocess/test_typhoon_trajectory.py

Output: test_typhoon_trajectory.png  (saved in current directory)
"""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")   # headless
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.patches import Rectangle
import matplotlib.patheffects as pe
from pyproj import Proj

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from preprocess.himawari_s3 import (
    fetch_b13_fulldisc,
    snap_to_10min,
    NATIVE_HW,
)

# ── Config ────────────────────────────────────────────────────────────────────

TYPHOON_ID  = "202225"           # most recent typhoon in the WP dataset
PEAK_TIME   = datetime(2022, 12, 11, 18, 0, tzinfo=timezone.utc)  # min pressure
OUT_HW      = (1000, 1000)       # target resolution
CACHE_DIR   = PROJECT_ROOT / "data" / "cache" / "hsd"   # keep for reruns
OUT_PNG     = Path("test_typhoon_trajectory.png")

# AHI geostationary projection parameters (Himawari-8/9)
# Satellite longitude: 140.7°E, orbital height: 35,785,831 m
_GEOS_PROJ = Proj(proj="geos", lon_0=140.7, h=35_785_831, sweep="y", ellps="WGS84")

# Native full-disk grid: 5500×5500, pixel size = 2 km, centred on sub-satellite point
# After 5500→OUT_HW[0] downsampling: each output pixel covers NATIVE_HW[0]//OUT_HW[0] native pixels
_NATIVE_N   = NATIVE_HW[0]          # 5500
_SCALE      = _NATIVE_N // OUT_HW[0]  # 5 (for 1000-px output)
# Half-width of the AHI full-disk in projection metres (2 km × 5500/2)
_HALF_M     = (_NATIVE_N / 2) * 2000.0   # 5_500_000 m

# Approximate geographic extent (used only for imshow extent labelling)
DISK_LAT_RANGE = (-60.0, 60.0)
DISK_LON_RANGE = (80.0, 200.0)


# ── Coordinate helpers ────────────────────────────────────────────────────────

def latlon_to_pixel(lat: float, lon: float, hw: tuple[int, int]) -> tuple[float, float]:
    """
    Convert geographic (lat, lon) → pixel (row, col) in the downsampled array.
    Uses the exact AHI geostationary projection via pyproj.
    Returns (row, col) as floats; may be outside [0, hw) for off-disk points.
    """
    H, W = hw
    # Forward projection: (lon, lat) → (x, y) in metres
    x, y = _GEOS_PROJ(lon, lat)
    # Map metres → native pixel index (origin = top-left corner)
    col_native = (x + _HALF_M) / (2 * _HALF_M) * _NATIVE_N
    row_native = (_HALF_M - y) / (2 * _HALF_M) * _NATIVE_N
    # Scale to downsampled grid
    col = col_native / _SCALE
    row = row_native / _SCALE
    return row, col


def pixel_to_latlon(row: float, col: float, hw: tuple[int, int]) -> tuple[float, float]:
    """Inverse: downsampled pixel (row, col) → (lat, lon)."""
    H, W = hw
    x = (col / W * _NATIVE_N) / _NATIVE_N * (2 * _HALF_M) - _HALF_M
    y = _HALF_M - (row / H * _NATIVE_N) / _NATIVE_N * (2 * _HALF_M)
    lon, lat = _GEOS_PROJ(x, y, inverse=True)
    return lat, lon

# ── Load typhoon metadata ─────────────────────────────────────────────────────

def load_track(raw_dir: Path, typhoon_id: str) -> pd.DataFrame:
    csv = raw_dir / "WP" / "aux_data.csv"
    df = pd.read_csv(csv, dtype={"id": str})
    df["timestamp"] = pd.to_datetime(
        df[["year", "month", "day", "hour"]].assign(minute=0, second=0), utc=True
    )
    track = df[df["id"] == typhoon_id].copy().rename(columns={"lng": "lon", "intp": "interpolated"})
    return track.sort_values("timestamp").reset_index(drop=True)


def latlon_to_pixel(lat: float, lon: float, hw: tuple[int, int]) -> tuple[float, float]:
    """Map geographic (lat, lon) to pixel (row, col) in the full-disk array."""
    H, W = hw
    lat_min, lat_max = DISK_LAT_RANGE
    lon_min, lon_max = DISK_LON_RANGE
    col = (lon - lon_min) / (lon_max - lon_min) * W
    row = (lat_max - lat) / (lat_max - lat_min) * H   # latitude flipped (north=top)
    return row, col


# ── Download ──────────────────────────────────────────────────────────────────

def download_frame(dt: datetime, cache_dir: Path) -> np.ndarray:
    cache_dir.mkdir(parents=True, exist_ok=True)
    snapped = snap_to_10min(dt)
    print(f"Downloading Himawari-8 B13 for {snapped.isoformat()} …")
    arr = fetch_b13_fulldisc(dt, out_hw=OUT_HW, cache_dir=cache_dir)
    if arr is None:
        raise RuntimeError(
            f"No data returned for {snapped.isoformat()}. "
            "Check network connectivity and S3 access."
        )
    print(f"  → array shape {arr.shape}, BT range {np.nanmin(arr):.1f}–{np.nanmax(arr):.1f} K")
    return arr


# ── Visualisation ─────────────────────────────────────────────────────────────

def make_ir_cmap():
    """Grey-scale colormap: cold cloud tops → white, warm sea → black (TV IR convention)."""
    return plt.cm.gray_r


def plot(track: pd.DataFrame, bt: np.ndarray, peak_dt: datetime) -> plt.Figure:
    cmap = make_ir_cmap()
    vmin, vmax = 180.0, 310.0    # typical BT range (K)

    fig = plt.figure(figsize=(18, 11), facecolor="#1a1a2e")
    fig.suptitle(
        f"Typhoon {TYPHOON_ID}  ·  Himawari-8 B13 (10.4 µm)  ·  {peak_dt.strftime('%Y-%m-%d %H:%M UTC')}",
        color="white", fontsize=15, fontweight="bold", y=0.98,
    )

    # ── colour scale for track time ────────────────────────────────────────
    t0 = track["timestamp"].iloc[0].timestamp()
    t1 = track["timestamp"].iloc[-1].timestamp()
    track_norm = [(r["timestamp"].timestamp() - t0) / (t1 - t0) for _, r in track.iterrows()]
    track_cmap = plt.cm.plasma

    # ── Panel 1: full disk ─────────────────────────────────────────────────
    ax1 = fig.add_axes([0.02, 0.10, 0.48, 0.82])
    ax1.set_facecolor("black")
    im1 = ax1.imshow(bt, cmap=cmap, vmin=vmin, vmax=vmax, origin="upper",
                     extent=[DISK_LON_RANGE[0], DISK_LON_RANGE[1],
                             DISK_LAT_RANGE[0], DISK_LAT_RANGE[1]],
                     aspect="auto", interpolation="nearest")

    # Track overlay
    lons = track["lon"].values
    lats = track["lat"].values
    ax1.scatter(lons, lats, c=track_norm, cmap=track_cmap, s=12,
                linewidths=0, zorder=3, alpha=0.85)
    ax1.plot(lons, lats, color="white", lw=0.6, alpha=0.5, zorder=2)

    # Peak marker
    peak_row = track[track["timestamp"] == peak_dt]
    if len(peak_row):
        peak_lon = peak_row.iloc[0]["lon"]
        peak_lat = peak_row.iloc[0]["lat"]
    else:
        # closest to peak time
        idx = (track["timestamp"] - peak_dt).abs().idxmin()
        peak_lon = track.loc[idx, "lon"]
        peak_lat = track.loc[idx, "lat"]

    ax1.plot(peak_lon, peak_lat, "o", ms=10, mfc="none", mec="#ff6b6b",
             mew=2, zorder=5)
    ax1.annotate("Peak", (peak_lon, peak_lat),
                 xytext=(peak_lon + 3, peak_lat + 2),
                 color="#ff6b6b", fontsize=9,
                 arrowprops=dict(arrowstyle="-", color="#ff6b6b", lw=1),
                 path_effects=[pe.withStroke(linewidth=2, foreground="black")])

    # Zoom box
    crop_deg = 15  # ±7.5° around typhoon
    ax1.add_patch(Rectangle(
        (peak_lon - crop_deg/2, peak_lat - crop_deg/2), crop_deg, crop_deg,
        linewidth=1.5, edgecolor="#ffd93d", facecolor="none", zorder=6,
    ))

    ax1.set_xlabel("Longitude (°E)", color="white")
    ax1.set_ylabel("Latitude (°N)", color="white")
    ax1.tick_params(colors="white")
    ax1.set_title("Full-disk B13", color="white", fontsize=11)
    for spine in ax1.spines.values():
        spine.set_edgecolor("#555")

    cb1 = fig.colorbar(im1, ax=ax1, fraction=0.025, pad=0.02, orientation="horizontal")
    cb1.set_label("Brightness Temperature (K)", color="white", fontsize=9)
    cb1.ax.xaxis.set_tick_params(color="white")
    plt.setp(cb1.ax.xaxis.get_ticklabels(), color="white", fontsize=8)

    # ── Panel 2: typhoon crop ─────────────────────────────────────────────
    ax2 = fig.add_axes([0.55, 0.48, 0.40, 0.44])
    ax2.set_facecolor("black")

    # Exact pixel position of typhoon centre via geos projection
    pr, pc = latlon_to_pixel(peak_lat, peak_lon, OUT_HW)
    # crop_deg in latitude ≈ crop_deg/2 * (OUT_HW[0] / 120) pixels (120° visible lat span)
    half = max(int(OUT_HW[0] * (crop_deg / 2) / 120.0), 30)
    r0 = max(0, int(pr) - half)
    r1 = min(OUT_HW[0], int(pr) + half)
    c0 = max(0, int(pc) - half)
    c1 = min(OUT_HW[1], int(pc) + half)

    crop = bt[r0:r1, c0:c1]

    # Compute geographic extent of the crop via inverse projection
    lat_r0_c0, lon_r0_c0 = pixel_to_latlon(r0, c0, OUT_HW)
    lat_r1_c1, lon_r1_c1 = pixel_to_latlon(r1, c1, OUT_HW)
    lon_extent = [lon_r0_c0, lon_r1_c1]
    lat_extent = [lat_r1_c1, lat_r0_c0]   # imshow: bottom lat first

    im2 = ax2.imshow(crop, cmap=cmap, vmin=vmin, vmax=vmax, origin="upper",
                     extent=[lon_extent[0], lon_extent[1], lat_extent[0], lat_extent[1]],
                     aspect="auto", interpolation="bicubic")

    # Typhoon centre marker — exact position from geos projection
    ax2.plot(peak_lon, peak_lat, "+", ms=14, mew=2, color="#ff6b6b", zorder=5,
             label="Typhoon centre (Digital Typhoon)")

    # Min BT location (coldest cloud top = eye-wall convection)
    if not np.all(np.isnan(crop)):
        min_bt = float(np.nanmin(crop))
        min_rc  = np.unravel_index(np.nanargmin(crop), crop.shape)
        min_lat, min_lon = pixel_to_latlon(r0 + min_rc[0], c0 + min_rc[1], OUT_HW)
        ax2.plot(min_lon, min_lat, "x", ms=10, mew=2, color="#ffd93d", zorder=5,
                 label=f"Min BT {min_bt:.0f} K (eye-wall)")
        ax2.legend(fontsize=7, facecolor="#111", labelcolor="white",
                   loc="lower left", framealpha=0.7)

    ax2.set_xlabel("Lon (°E)", color="white", fontsize=9)
    ax2.set_ylabel("Lat (°N)", color="white", fontsize=9)
    ax2.tick_params(colors="white", labelsize=8)
    ax2.set_title(
        f"Zoomed ±{crop_deg/2:.0f}°  |  min BT {min_bt:.0f} K  |  "
        f"centre offset {np.hypot(min_lon-peak_lon, min_lat-peak_lat):.1f}°",
        color="white", fontsize=9,
    )
    for spine in ax2.spines.values():
        spine.set_edgecolor("#ffd93d")
    cb2 = fig.colorbar(im2, ax=ax2, fraction=0.03, pad=0.02)
    cb2.ax.yaxis.set_tick_params(color="white")
    plt.setp(cb2.ax.yaxis.get_ticklabels(), color="white", fontsize=8)

    # ── Panel 3: BT time-series at typhoon centre ─────────────────────────
    ax3 = fig.add_axes([0.55, 0.24, 0.40, 0.18])
    ax3.set_facecolor("#0d0d1a")

    # Estimate per-frame BT at typhoon centre from the full-disk array
    # (Only for the one downloaded frame; others would need extra downloads)
    hours = (
        (track["timestamp"] - track["timestamp"].iloc[0]).dt.total_seconds() / 3600
    ).tolist()
    pressures = track["pressure"].values
    t0_ts = track["timestamp"].iloc[0]
    peak_hour = (pd.Timestamp(peak_dt) - t0_ts).total_seconds() / 3600

    # min BT in a ±half-px window around the typhoon centre (eye-wall coldest top)
    pr_ctr = int(np.clip(latlon_to_pixel(peak_lat, peak_lon, OUT_HW)[0], 0, OUT_HW[0]-1))
    pc_ctr = int(np.clip(latlon_to_pixel(peak_lat, peak_lon, OUT_HW)[1], 0, OUT_HW[1]-1))
    search_r = max(half, 20)
    rr0 = max(0, pr_ctr - search_r); rr1 = min(OUT_HW[0], pr_ctr + search_r)
    rc0 = max(0, pc_ctr - search_r); rc1 = min(OUT_HW[1], pc_ctr + search_r)
    eyewall_min_bt = float(np.nanmin(bt[rr0:rr1, rc0:rc1]))

    ax3.plot(hours, pressures, color="#4ecdc4", lw=1.8)
    ax3.axvline(peak_hour, color="#ffd93d", lw=1, ls="--", alpha=0.8)
    ax3.plot(peak_hour, pressures[np.argmin(np.abs(np.array(hours) - peak_hour))],
             "o", ms=7, color="#ffd93d", zorder=5)
    ax3.annotate(
        f"Eye-wall min BT={eyewall_min_bt:.0f} K\nP={np.nanmin(pressures):.0f} hPa",
        xy=(peak_hour, np.nanmin(pressures)),
        xytext=(peak_hour + 4, np.nanmin(pressures) + 2),
        color="#ffd93d", fontsize=8,
        arrowprops=dict(arrowstyle="->", color="#ffd93d", lw=0.8),
        path_effects=[pe.withStroke(linewidth=1.5, foreground="black")],
    )
    ax3.set_ylabel("Pressure (hPa)", color="#4ecdc4", fontsize=9)
    ax3.tick_params(colors="white", labelsize=8)
    ax3.set_facecolor("#0d0d1a")
    for spine in ax3.spines.values():
        spine.set_edgecolor("#333")
    ax3.set_title("Typhoon intensity over time", color="white", fontsize=10)
    ax3.set_xlabel("Hours since genesis", color="white", fontsize=9)

    # ── Panel 4: grade timeline ────────────────────────────────────────────
    ax4 = fig.add_axes([0.55, 0.06, 0.40, 0.13])
    ax4.set_facecolor("#0d0d1a")

    grades = track["grade"].values
    grade_cmap = matplotlib.colormaps["RdYlGn_r"].resampled(6)
    for i in range(len(hours) - 1):
        ax4.fill_betweenx(
            [0, 1], hours[i], hours[i+1],
            color=grade_cmap((grades[i] - 2) / 5), alpha=0.85,
        )
    ax4.axvline(peak_hour, color="#ffd93d", lw=1, ls="--", alpha=0.8)
    ax4.set_xlim(hours[0], hours[-1])
    ax4.set_ylim(0, 1)
    ax4.set_yticks([])
    ax4.set_xlabel("Hours since genesis", color="white", fontsize=9)
    ax4.set_title("Intensity grade (green=2, red=6)", color="white", fontsize=9)
    ax4.tick_params(colors="white", labelsize=8)
    for spine in ax4.spines.values():
        spine.set_edgecolor("#333")

    # Grade colorbar
    sm = plt.cm.ScalarMappable(cmap=grade_cmap, norm=mcolors.BoundaryNorm([2,3,4,5,6,7], 6))
    sm.set_array([])
    cb4 = fig.colorbar(sm, ax=ax4, orientation="vertical", fraction=0.05, pad=0.02)
    cb4.set_ticks([2.5, 3.5, 4.5, 5.5, 6.5])
    cb4.set_ticklabels(["TD", "TS", "STS", "T", "VT"])
    cb4.ax.yaxis.set_tick_params(color="white", labelsize=7)
    plt.setp(cb4.ax.yaxis.get_ticklabels(), color="white")

    # Track colorbar (for panel 1)
    ax_cb = fig.add_axes([0.03, 0.07, 0.44, 0.015])
    sm2 = plt.cm.ScalarMappable(cmap=track_cmap, norm=mcolors.Normalize(0, 1))
    sm2.set_array([])
    cb_track = fig.colorbar(sm2, cax=ax_cb, orientation="horizontal")
    t_labels = [track["timestamp"].iloc[0].strftime("%m/%d"),
                track["timestamp"].iloc[len(track)//2].strftime("%m/%d"),
                track["timestamp"].iloc[-1].strftime("%m/%d")]
    cb_track.set_ticks([0, 0.5, 1.0])
    cb_track.set_ticklabels(t_labels)
    cb_track.set_label("Track time →", color="white", fontsize=8)
    cb_track.ax.xaxis.set_tick_params(color="white", labelsize=8)
    plt.setp(cb_track.ax.xaxis.get_ticklabels(), color="white")

    return fig


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    raw_dir = PROJECT_ROOT / "data" / "raw" / "digital_typhoon"
    print(f"Loading track for typhoon {TYPHOON_ID} …")
    track = load_track(raw_dir, TYPHOON_ID)
    print(f"  {len(track)} frames, "
          f"{track['timestamp'].iloc[0].strftime('%Y-%m-%d')} → "
          f"{track['timestamp'].iloc[-1].strftime('%Y-%m-%d')}")

    bt = download_frame(PEAK_TIME, CACHE_DIR)

    print("Rendering figure …")
    fig = plot(track, bt, PEAK_TIME)

    out = OUT_PNG.resolve()
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved → {out}")


if __name__ == "__main__":
    main()
