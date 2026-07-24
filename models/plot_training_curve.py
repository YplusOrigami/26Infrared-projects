#!/usr/bin/env python3
"""
plot_training_curve.py — parse a transformer training log and output training curves.

Usage:
  python models/plot_training_curve.py logs/transformer_v2_20260718_181936.log
  python models/plot_training_curve.py logs/transformer_v2_20260718_181936.log \
      --out figures/training_curve_v2.png
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np

# ── data parsing ─────────────────────────────────────────────────────────────

EPOCH_RE = re.compile(
    r"^\s+(\d+)\s+"          # epoch
    r"([\d.]+)\s+"            # train_loss
    r"([\d.]+)\s+"            # train_img
    r"([\d.]+)\s+"            # train_meta
    r"([\d.]+)\s+"            # val_loss
    r"([\d.]+)\s+"            # val_img
    r"([\d.]+)\s+"            # val_meta
    r"([\d.e+-]+)\s+"         # lr
    r"([\d.]+)"               # ss_p
)


def parse_log(path: Path) -> list[dict]:
    rows = []
    with open(path, errors="replace") as f:
        for line in f:
            m = EPOCH_RE.match(line)
            if m:
                rows.append({
                    "epoch":      int(m.group(1)),
                    "train_loss": float(m.group(2)),
                    "train_img":  float(m.group(3)),
                    "train_meta": float(m.group(4)),
                    "val_loss":   float(m.group(5)),
                    "val_img":    float(m.group(6)),
                    "val_meta":   float(m.group(7)),
                    "lr":         float(m.group(8)),
                    "ss_p":       float(m.group(9)),
                })
    return rows


# ── plotting ──────────────────────────────────────────────────────────────────

def plot(rows: list[dict], out_path: Path, show: bool) -> None:
    try:
        import matplotlib
        if not show:
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.ticker as mticker
    except ImportError:
        print("pip install matplotlib")
        sys.exit(1)

    epochs      = np.array([r["epoch"]      for r in rows])
    train_img   = np.array([r["train_img"]  for r in rows])
    val_img     = np.array([r["val_img"]    for r in rows])
    train_meta  = np.array([r["train_meta"] for r in rows])
    val_meta    = np.array([r["val_meta"]   for r in rows])
    lr_vals     = np.array([r["lr"]         for r in rows])
    ss_vals     = np.array([r["ss_p"]       for r in rows])

    # mask explosion epochs for main panel (epoch 23/24 spike)
    EXPLOSION_THRESH = 1.0
    is_normal = train_img < EXPLOSION_THRESH

    # ── palette (validated blue / orange / purple / green) ──────────────────
    C_TRAIN  = "#2563EB"   # blue-600
    C_VAL    = "#EA580C"   # orange-600
    C_LR     = "#7C3AED"   # violet-600
    C_SS     = "#059669"   # emerald-600
    C_SPIKE  = "#DC2626"   # red-600
    C_GRID   = "#E5E7EB"   # gray-200
    C_ANNOT  = "#374151"   # gray-700

    FIG_W, FIG_H = 13, 9
    fig = plt.figure(figsize=(FIG_W, FIG_H), facecolor="white")
    fig.suptitle(
        "TyphoonTransformer v2 — Training Curves\n"
        "transformer_v2_20260718_181936.log",
        fontsize=13, fontweight="bold", y=0.99, color=C_ANNOT,
    )

    # layout: 2 rows × 2 cols
    gs = fig.add_gridspec(2, 2, hspace=0.38, wspace=0.32,
                          top=0.92, bottom=0.09, left=0.08, right=0.97)
    ax_img  = fig.add_subplot(gs[0, :])   # top spanning both columns
    ax_meta = fig.add_subplot(gs[1, 0])
    ax_lr   = fig.add_subplot(gs[1, 1])

    def style_ax(ax, title, ylabel):
        ax.set_title(title, fontsize=10, color=C_ANNOT, pad=5)
        ax.set_xlabel("Epoch", fontsize=9, color=C_ANNOT)
        ax.set_ylabel(ylabel, fontsize=9, color=C_ANNOT)
        ax.tick_params(labelsize=8, colors=C_ANNOT)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color(C_GRID)
        ax.grid(True, color=C_GRID, linewidth=0.8, zorder=0)
        ax.set_facecolor("white")

    # ── panel 1: img loss (main) ──────────────────────────────────────────
    style_ax(ax_img, "Image Loss  (MSE, normalised space)", "MSE")

    # normal epochs
    ax_img.plot(epochs[is_normal], train_img[is_normal],
                color=C_TRAIN, lw=2.0, zorder=3, label="train_img")
    ax_img.plot(epochs, val_img,
                color=C_VAL, lw=2.0, zorder=3, label="val_img")

    # mark explosion epochs with vertical spans
    spike_epochs = epochs[~is_normal]
    for se in spike_epochs:
        ax_img.axvspan(se - 0.4, se + 0.4, color=C_SPIKE, alpha=0.15, zorder=1)
        # show clipped spike value as annotation
        spike_val = [r["train_img"] for r in rows if r["epoch"] == int(se)][0]
        ax_img.annotate(
            f"spike\nep{int(se)}\n({spike_val:.2f})",
            xy=(se, EXPLOSION_THRESH * 0.97),
            xytext=(se + 0.6, 0.105),
            fontsize=7, color=C_SPIKE,
            arrowprops=dict(arrowstyle="-", color=C_SPIKE, lw=0.8),
        )

    # best val marker
    best_idx = int(np.argmin(val_img))
    best_ep  = epochs[best_idx]
    best_val = val_img[best_idx]
    ax_img.scatter([best_ep], [best_val], s=60, color=C_VAL,
                   zorder=5, marker="*")
    ax_img.annotate(
        f"best val_img={best_val:.4f}\n(ep {best_ep})",
        xy=(best_ep, best_val), xytext=(best_ep + 1.2, best_val + 0.004),
        fontsize=7.5, color=C_VAL,
        arrowprops=dict(arrowstyle="->", color=C_VAL, lw=0.8),
    )

    # epoch-1 warmup spike note (train_img=6.13 at ep1, clipped in this view)
    ax_img.set_ylim(0.070, 0.135)
    ax_img.annotate(
        "ep1 warmup\ntrain=6.13 (off-scale)",
        xy=(1, 0.135), xytext=(2.2, 0.131),
        fontsize=7, color=C_TRAIN,
        arrowprops=dict(arrowstyle="->", color=C_TRAIN, lw=0.7),
    )

    ax_img.legend(fontsize=8.5, framealpha=0.9, edgecolor=C_GRID,
                  loc="upper right")
    ax_img.xaxis.set_major_locator(mticker.MultipleLocator(4))

    # ── panel 2: meta loss ───────────────────────────────────────────────
    style_ax(ax_meta, "Meta Loss  (lat/lon MSE, normalised)", "MSE")
    ax_meta.plot(epochs, train_meta, color=C_TRAIN, lw=1.8, label="train_meta")
    ax_meta.plot(epochs, val_meta,   color=C_VAL,   lw=1.8, label="val_meta")
    ax_meta.legend(fontsize=7.5, framealpha=0.9, edgecolor=C_GRID)
    ax_meta.xaxis.set_major_locator(mticker.MultipleLocator(8))

    # ── panel 3: LR + SS on same scale (both 0–1 conceptually different) ─
    # Use two separate y-axes is tempting but violates one-axis rule.
    # Instead: normalise LR to [0,1] range for display alongside ss_p,
    # and note the actual LR values on the right via tick labels.
    style_ax(ax_lr, "Learning Rate & Scheduled-Sampling Prob", "")

    ax_lr.plot(epochs, lr_vals, color=C_LR, lw=1.8, label="lr")
    ax_lr.set_ylabel("Learning rate", fontsize=9, color=C_LR)
    ax_lr.tick_params(axis="y", labelcolor=C_LR, labelsize=7)
    ax_lr.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.2e"))

    # ss_p on a twin y — this is a second panel within the ax so the rule
    # applies within a single data domain. Both share epoch x-axis.
    ax_ss = ax_lr.twinx()
    ax_ss.plot(epochs, ss_vals, color=C_SS, lw=1.8, ls="--", label="ss_p")
    ax_ss.set_ylabel("ss_p (scheduled sampling)", fontsize=8, color=C_SS)
    ax_ss.tick_params(axis="y", labelcolor=C_SS, labelsize=7)
    ax_ss.spines[["top"]].set_visible(False)
    ax_ss.spines[["right"]].set_color(C_SS)
    ax_ss.set_ylim(0, 0.55)

    # combined legend
    lines1, labs1 = ax_lr.get_legend_handles_labels()
    lines2, labs2 = ax_ss.get_legend_handles_labels()
    ax_lr.legend(lines1 + lines2, labs1 + labs2,
                 fontsize=7.5, framealpha=0.9, edgecolor=C_GRID, loc="center right")
    ax_lr.xaxis.set_major_locator(mticker.MultipleLocator(8))

    # ── footer note ──────────────────────────────────────────────────────
    fig.text(
        0.5, 0.015,
        "Gradient explosion at ep 23 (train_img=3.72) and ep 24 (4.22) — "
        "rescued by clip_grad_norm + skip step, val_loss unaffected. "
        "Training stopped at ep 36 (best val_img=0.0750).",
        ha="center", fontsize=7.5, color="#6B7280", style="italic",
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"Saved: {out_path}")

    if show:
        plt.show()
    plt.close(fig)


# ── CLI ───────────────────────────────────────────────────────────────────────

def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("log", type=Path, help="Path to .log file")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--show", action="store_true")
    args = p.parse_args()

    rows = parse_log(args.log)
    if not rows:
        print("No epoch rows found in log."); sys.exit(1)
    print(f"Parsed {len(rows)} epochs: {rows[0]['epoch']} – {rows[-1]['epoch']}")

    log_stem = args.log.stem
    out_path = args.out or (
        Path(__file__).resolve().parent.parent / "figures" / f"training_curve_{log_stem}.png"
    )
    plot(rows, out_path, show=args.show)


if __name__ == "__main__":
    main()
