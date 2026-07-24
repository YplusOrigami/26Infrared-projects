#!/usr/bin/env python3
"""
quick_demo.py — fixed-window demo: frames 1-6 as input, predict 7-14

Usage
-----
  python models/quick_demo.py
  python models/quick_demo.py --model transformer
  python models/quick_demo.py --typhoon-id 197804
  python models/quick_demo.py --out figures/quick_demo.png --no-show
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

BT_MEAN   = 250.0
BT_STD    = 30.0
META_MEAN = np.array([20.0, 140.0, 990.0, 30.0], dtype=np.float32)
META_STD  = np.array([10.0,  20.0, 15.0,  20.0], dtype=np.float32)

T_IN     = 6
T_PRED   = 8   # predict frames 7-14


# ── helpers (copied from inference_demo.py) ───────────────────────────────────

def load_zarr(zarr_path: Path):
    import zarr
    store = zarr.open(str(zarr_path))
    if hasattr(store, "oindex"):
        return store
    return zarr.open_array(str(zarr_path), mode="r")


def read_frame(zarr_store, fi: int) -> np.ndarray:
    if hasattr(zarr_store, "oindex"):
        raw = np.asarray(zarr_store[fi, 0]).astype(np.float32)
    else:
        raw = np.asarray(zarr_store.oindex[fi, 0]).astype(np.float32)
    return (raw - BT_MEAN) / BT_STD


def meta_row(meta_df: pd.DataFrame, fi: int) -> np.ndarray:
    r = meta_df.loc[fi]
    return np.array([r["lat"], r["lon"], r["pressure"], r["wind"]], dtype=np.float32)


def load_model(model_name: str, ckpt_dir: Path, device: torch.device) -> nn.Module:
    if model_name == "convlstm":
        from models.convlstm_baseline import TyphoonConvLSTM
        model = TyphoonConvLSTM(img_hw=(256, 256)).to(device)
        ckpt  = ckpt_dir / "convlstm_best.pt"
    else:
        from models.transformer_baseline import TyphoonTransformer
        model = TyphoonTransformer(img_hw=(256, 256)).to(device)
        ckpt  = ckpt_dir / "transformer_best.pt"
    if not ckpt.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt}")
    model.load_state_dict(torch.load(ckpt, map_location=device))
    model.eval()
    print(f"Loaded {ckpt}")
    return model


# ── inference ─────────────────────────────────────────────────────────────────

@torch.no_grad()
def predict(model, zarr_store, meta_df, frame_idxs, device):
    """
    Use frame_idxs[0:T_IN] as input; autoregressively predict T_PRED steps.
    Returns pred_imgs (T_PRED,H,W), gt_imgs (T_PRED,H,W),
            pred_latlon (T_PRED,2), gt_latlon (T_PRED,2).
    """
    window_imgs = [read_frame(zarr_store, fi) for fi in frame_idxs[:T_IN]]
    window_meta = [meta_row(meta_df, fi)       for fi in frame_idxs[:T_IN]]

    cur_lat = window_meta[-1][0]
    cur_lon = window_meta[-1][1]

    pred_imgs, gt_imgs, pred_ll, gt_ll = [], [], [], []

    for step in range(T_PRED):
        tgt_fi = frame_idxs[T_IN + step]

        imgs_t = torch.from_numpy(
            np.stack(window_imgs)[:, None]
        ).unsqueeze(0).to(device)                          # (1,T,1,H,W)

        meta_arr  = np.stack(window_meta)
        meta_norm = (meta_arr - META_MEAN) / META_STD
        meta_t    = torch.from_numpy(meta_norm).unsqueeze(0).to(device)  # (1,T,4)

        pred_img_t, pred_delta_t = model(imgs_t, meta_t)
        pred_img_np = pred_img_t.squeeze().cpu().numpy()
        delta_deg   = pred_delta_t.squeeze().cpu().numpy() * META_STD[:2]
        pred_lat    = cur_lat + delta_deg[0]
        pred_lon    = cur_lon + delta_deg[1]

        gt_img_np = read_frame(zarr_store, tgt_fi)
        gt_m      = meta_row(meta_df, tgt_fi)

        pred_imgs.append(pred_img_np)
        gt_imgs.append(gt_img_np)
        pred_ll.append([pred_lat, pred_lon])
        gt_ll.append([gt_m[0], gt_m[1]])

        # slide window
        window_imgs = window_imgs[1:] + [pred_img_np]
        window_meta = window_meta[1:] + [
            np.array([pred_lat, pred_lon, gt_m[2], gt_m[3]], dtype=np.float32)
        ]
        cur_lat, cur_lon = pred_lat, pred_lon

    return (
        np.stack(pred_imgs),
        np.stack(gt_imgs),
        np.array(pred_ll, dtype=np.float32),
        np.array(gt_ll,   dtype=np.float32),
    )


# ── visualize ─────────────────────────────────────────────────────────────────

def visualize(pred_imgs, gt_imgs, pred_ll, gt_ll,
              input_imgs, input_ll,
              typhoon_id, model_name, out_path, show):
    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec

    def bt(x):
        return x * BT_STD + BT_MEAN

    vmin = bt(gt_imgs).min()
    vmax = bt(gt_imgs).max()

    fig = plt.figure(figsize=(22, 13), constrained_layout=False)
    fig.suptitle(
        f"Typhoon {typhoon_id}  |  {model_name.upper()}  "
        f"— Input frames 1-{T_IN}, Autoregressive prediction frames {T_IN+1}-{T_IN+T_PRED}",
        fontsize=13, y=0.99,
    )

    # top grid: 3 rows (Pred / GT / |err|) × (T_IN input cols + T_PRED pred cols + colorbar)
    n_total = T_IN + T_PRED
    gs_top = gridspec.GridSpec(
        3, n_total + 1,
        figure=fig,
        top=0.93, bottom=0.38,
        hspace=0.06, wspace=0.03,
        width_ratios=[1] * n_total + [0.04],
    )
    gs_bot = gridspec.GridSpec(
        1, 1, figure=fig, top=0.33, bottom=0.05,
    )

    row_labels = ["Pred", "GT", "|Pred-GT|"]
    im_ref = err_ref = None

    # input columns: show GT only (pred = GT for input frames)
    for col in range(T_IN):
        frame_bt = bt(input_imgs[col])
        for row in range(3):
            ax = fig.add_subplot(gs_top[row, col])
            ax.set_xticks([]); ax.set_yticks([])
            if row < 2:
                im = ax.imshow(frame_bt, cmap="RdBu_r", vmin=vmin, vmax=vmax,
                               interpolation="nearest", aspect="auto")
                if row == 0 and col == 0:
                    im_ref = im
            else:
                ax.imshow(np.zeros_like(frame_bt), cmap="hot_r", vmin=0, vmax=1,
                          interpolation="nearest", aspect="auto")
            if row == 0:
                ax.set_title(f"in t{col+1}", fontsize=8, color="steelblue")
            if col == 0:
                ax.set_ylabel(row_labels[row], fontsize=8)
        # light blue background to distinguish input zone
        for row in range(3):
            fig.add_subplot(gs_top[row, col]).set_facecolor("#eef4fb")

    # prediction columns
    for i in range(T_PRED):
        col = T_IN + i
        pred_bt = bt(pred_imgs[i])
        gt_bt   = bt(gt_imgs[i])
        err     = np.abs(pred_bt - gt_bt)

        for row, (data, cmap, vlo, vhi) in enumerate([
            (pred_bt, "RdBu_r", vmin, vmax),
            (gt_bt,   "RdBu_r", vmin, vmax),
            (err,     "hot_r",  0,    err.max() + 1e-6),
        ]):
            ax = fig.add_subplot(gs_top[row, col])
            ax.set_xticks([]); ax.set_yticks([])
            im = ax.imshow(data, cmap=cmap, vmin=vlo, vmax=vhi,
                           interpolation="nearest", aspect="auto")
            if row == 2 and i == 0:
                err_ref = im
            elif row == 0 and i == 0:
                im_ref = im
            if row == 0:
                ax.set_title(f"t+{T_IN+i+1}", fontsize=8)

    # colorbars
    plt.colorbar(im_ref,  cax=fig.add_subplot(gs_top[0:2, n_total]), label="BT (K)")
    plt.colorbar(err_ref, cax=fig.add_subplot(gs_top[2,   n_total]), label="|Error| (K)")

    # ── track plot ────────────────────────────────────────────────────────────
    ax_t = fig.add_subplot(gs_bot[0, 0])

    ax_t.plot(input_ll[:, 1], input_ll[:, 0], "s--", color="steelblue",
              lw=1.2, ms=6, label=f"Input t1-t{T_IN} (GT)", zorder=3)
    ax_t.plot(gt_ll[:, 1],   gt_ll[:, 0],   "o-",  color="forestgreen",
              lw=1.5, ms=4, label=f"GT t{T_IN+1}-t{T_IN+T_PRED}", zorder=4)
    ax_t.plot(pred_ll[:, 1], pred_ll[:, 0], "^--", color="tomato",
              lw=1.5, ms=4, label=f"Pred t{T_IN+1}-t{T_IN+T_PRED}", zorder=4)

    for i in range(T_PRED):
        ax_t.annotate(f"t{T_IN+i+1}", xy=(gt_ll[i,1], gt_ll[i,0]),
                      fontsize=6, color="forestgreen",
                      xytext=(3, 3), textcoords="offset points")

    # error text box
    lines = []
    for i in range(T_PRED):
        dlat = pred_ll[i,0] - gt_ll[i,0]
        dlon = pred_ll[i,1] - gt_ll[i,1]
        dist = np.sqrt(dlat**2 + dlon**2) * 111.0
        lines.append(f"t{T_IN+i+1:2d}: Δlat={dlat:+.2f}°  Δlon={dlon:+.2f}°  (~{dist:.0f} km)")

    ax_t.text(1.02, 0.98, "\n".join(lines),
              transform=ax_t.transAxes, fontsize=7, va="top",
              fontfamily="monospace",
              bbox=dict(boxstyle="round,pad=0.4", facecolor="lightyellow", alpha=0.8))

    # inset error curve
    ax_e = ax_t.inset_axes([0.01, 0.01, 0.32, 0.38])
    xs = list(range(T_IN + 1, T_IN + T_PRED + 1))
    ax_e.plot(xs, np.abs(pred_ll[:,0] - gt_ll[:,0]), color="tomato",    lw=1.2, label="|Δlat|")
    ax_e.plot(xs, np.abs(pred_ll[:,1] - gt_ll[:,1]), color="steelblue", lw=1.2, label="|Δlon|")
    ax_e.set_xlabel("Frame", fontsize=6)
    ax_e.set_ylabel("Error (deg)", fontsize=6)
    ax_e.set_title("Track error", fontsize=7)
    ax_e.tick_params(labelsize=6)
    ax_e.legend(fontsize=6)
    ax_e.grid(True, lw=0.3, alpha=0.4)

    ax_t.set_xlabel("Longitude (deg E)", fontsize=9)
    ax_t.set_ylabel("Latitude (deg N)", fontsize=9)
    ax_t.set_title(f"Track: input t1-t{T_IN} (blue) → predicted vs GT t{T_IN+1}-t{T_IN+T_PRED}",
                   fontsize=10)
    ax_t.legend(fontsize=8, loc="best")
    ax_t.grid(True, lw=0.4, alpha=0.5)

    fig.subplots_adjust(left=0.04, right=0.89, top=0.97, bottom=0.03)

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        print(f"Saved: {out_path}")
    if show:
        plt.show()
    plt.close(fig)


# ── main ──────────────────────────────────────────────────────────────────────

def build_parser():
    p = argparse.ArgumentParser(prog="quick_demo",
        description=f"Fixed window: frames 1-{T_IN} as input, predict {T_IN+1}-{T_IN+T_PRED}.")
    p.add_argument("--model",       choices=["convlstm", "transformer"], default="convlstm")
    p.add_argument("--benchmark-dir", type=Path,
                   default=PROJECT_ROOT / "data" / "benchmark" / "typhoon_prediction")
    p.add_argument("--ckpt-dir",    type=Path,
                   default=PROJECT_ROOT / "models" / "checkpoints")
    p.add_argument("--typhoon-id",  type=str, default=None,
                   help="Typhoon ID (default: longest sequence)")
    p.add_argument("--start-frame", type=int, default=0,
                   help="Offset within the typhoon sequence (default: 0)")
    p.add_argument("--out",         type=Path, default=None,
                   help="Output PNG path (auto-generated if omitted)")
    p.add_argument("--no-show",     action="store_true")
    p.add_argument("--device",      default="auto")
    return p


def resolve_device(arg):
    if arg != "auto":
        return torch.device(arg)
    if torch.cuda.is_available():
        return torch.device("cuda")
    try:
        if torch.backends.mps.is_available():
            return torch.device("mps")
    except AttributeError:
        pass
    return torch.device("cpu")


def main():
    args   = build_parser().parse_args()
    device = resolve_device(args.device)
    show   = not args.no_show

    if not show:
        matplotlib.use("Agg")

    print(f"Device: {device}")

    cfg_path = args.benchmark_dir / "config.yaml"
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)
    zarr_path = Path(cfg["processed_dir"]) / "images.zarr"

    meta_full = pd.read_parquet(args.benchmark_dir / "train.parquet")
    meta_df   = meta_full.set_index("frame_idx")

    # select typhoon
    if args.typhoon_id:
        tid = args.typhoon_id
        if tid not in meta_full["typhoon_id"].values:
            print(f"Error: typhoon_id '{tid}' not found"); sys.exit(1)
    else:
        lengths = meta_full.groupby("typhoon_id").size()
        tid = lengths.idxmax()
        print(f"Auto-selected typhoon: {tid} ({lengths[tid]} frames)")

    grp = meta_full[meta_full["typhoon_id"] == tid].sort_values("frame_idx")
    all_idxs = grp["frame_idx"].tolist()

    start = args.start_frame
    needed = T_IN + T_PRED
    if start + needed > len(all_idxs):
        print(f"Error: need {needed} frames from offset {start}, "
              f"but sequence has only {len(all_idxs)}"); sys.exit(1)

    frame_idxs = all_idxs[start : start + needed]
    print(f"Typhoon {tid}: using frames at offsets {start}-{start+needed-1} "
          f"(frame_idx {frame_idxs[0]}..{frame_idxs[-1]})")

    zarr_store = load_zarr(zarr_path)
    model      = load_model(args.model, args.ckpt_dir, device)

    # ground-truth input frames & track
    input_imgs = np.stack([read_frame(zarr_store, fi) for fi in frame_idxs[:T_IN]])
    input_ll   = np.array([meta_row(meta_df, fi)[:2] for fi in frame_idxs[:T_IN]],
                          dtype=np.float32)

    pred_imgs, gt_imgs, pred_ll, gt_ll = predict(
        model, zarr_store, meta_df, frame_idxs, device
    )

    # print error table
    print(f"\n{'Frame':>6}  {'GT lat':>8}  {'GT lon':>8}  "
          f"{'Pred lat':>9}  {'Pred lon':>9}  {'Δlat':>7}  {'Δlon':>7}  {'km':>7}")
    print("─" * 75)
    for i in range(T_PRED):
        glat, glon = gt_ll[i]
        plat, plon = pred_ll[i]
        dlat, dlon = plat - glat, plon - glon
        dist = np.sqrt(dlat**2 + dlon**2) * 111.0
        print(f"  t{T_IN+i+1:2d}  {glat:8.3f}  {glon:8.3f}  "
              f"{plat:9.3f}  {plon:9.3f}  {dlat:+7.3f}  {dlon:+7.3f}  {dist:7.1f}")
    img_rmse = np.sqrt(np.mean((pred_imgs - gt_imgs)**2)) * BT_STD
    print("─" * 75)
    print(f"Image RMSE: {img_rmse:.2f} K   "
          f"|Δlat| mean: {np.abs(pred_ll[:,0]-gt_ll[:,0]).mean():.3f}°   "
          f"|Δlon| mean: {np.abs(pred_ll[:,1]-gt_ll[:,1]).mean():.3f}°")

    out_path = args.out or (
        PROJECT_ROOT / "figures" / f"quick_demo_{args.model}_{tid}_s{start}.png"
    )
    visualize(pred_imgs, gt_imgs, pred_ll, gt_ll,
              input_imgs, input_ll,
              tid, args.model, out_path, show)


if __name__ == "__main__":
    main()
