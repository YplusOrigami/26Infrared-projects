#!/usr/bin/env python3
"""
inference_v2.py -- TyphoonTransformer_v2 自回归推理 & 可视化

v2 与 v1 的关键差异
------------------
  scalar head 预测绝对归一化 (lat, lon)，非 delta：
    pred_latlon_norm ∈ R^2  （归一化空间）
    pred_lat = pred_latlon_norm[0] * META_STD[0] + META_MEAN[0]
    pred_lon = pred_latlon_norm[1] * META_STD[1] + META_MEAN[1]

Usage
-----
  python models/inference_v2.py                        # 自动选最长台风，自回归
  python models/inference_v2.py --typhoon-id 200514    # 指定台风
  python models/inference_v2.py --max-steps 24         # 最多预测 24 步
  python models/inference_v2.py --out figures/demo_tf2_autoregressive.png
  python models/inference_v2.py --no-show              # 无显示头（服务器）
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from models.transformer_baseline_v2 import TyphoonTransformer_v2

# ── 归一化常数（与训练保持一致）──────────────────────────────────────────────
BT_MEAN   = 250.0
BT_STD    = 30.0
META_MEAN = np.array([20.0, 140.0, 990.0, 30.0], dtype=np.float32)
META_STD  = np.array([10.0,  20.0,  15.0, 20.0], dtype=np.float32)

T_IN = 6   # 输入帧数


# ── 数据辅助 ──────────────────────────────────────────────────────────────────

def load_zarr(zarr_path: Path):
    import zarr
    store = zarr.open(str(zarr_path))
    return store if hasattr(store, "oindex") else zarr.open_array(str(zarr_path), mode="r")


def read_frame(zarr_store, fi: int) -> np.ndarray:
    """归一化单帧 (H, W) float32."""
    if hasattr(zarr_store, "oindex"):
        raw = np.asarray(zarr_store[fi, 0]).astype(np.float32)
    else:
        raw = np.asarray(zarr_store.oindex[fi, 0]).astype(np.float32)
    return (raw - BT_MEAN) / BT_STD


def meta_row(meta_df: pd.DataFrame, fi: int) -> np.ndarray:
    """原始（未归一化）标量 [lat, lon, pressure, wind]."""
    r = meta_df.loc[fi]
    return np.array([r["lat"], r["lon"], r["pressure"], r["wind"]], dtype=np.float32)


# ── 模型加载 ──────────────────────────────────────────────────────────────────

def load_model_v2(ckpt_dir: Path, device: torch.device) -> TyphoonTransformer_v2:
    ckpt = ckpt_dir / "transformer_v2_best.pt"
    if not ckpt.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt}")
    model = TyphoonTransformer_v2(img_hw=(256, 256), dim=64, n_heads=4).to(device)
    state = torch.load(ckpt, map_location=device)
    model.load_state_dict(state)
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Loaded v2 checkpoint: {ckpt}  ({n_params:,} parameters)")
    return model


# ── 自回归推理 ────────────────────────────────────────────────────────────────

@torch.no_grad()
def autoregressive_predict(
    model: TyphoonTransformer_v2,
    zarr_store,
    meta_df: pd.DataFrame,
    frame_idxs: list[int],
    device: torch.device,
    max_steps: int | None = None,
) -> dict:
    """
    用前 T_IN 帧作为窗口，自回归预测后续每一帧。
    预测帧滚入窗口，位置用模型绝对预测值（v2 scalar head）。

    Returns
    -------
    dict:
        pred_imgs    (S, H, W)  归一化图像
        gt_imgs      (S, H, W)
        pred_latlon  (S, 2)     度
        gt_latlon    (S, 2)
        gt_meta      (S, 4)
        step_range   list[int]
    """
    total   = len(frame_idxs)
    n_steps = total - T_IN
    if n_steps < 1:
        raise ValueError(f"序列太短（{total} 帧），至少需要 {T_IN + 1} 帧")
    if max_steps is not None:
        n_steps = min(n_steps, max_steps)

    # 初始化滑动窗口
    window_imgs = [read_frame(zarr_store, fi)  for fi in frame_idxs[:T_IN]]
    window_meta = [meta_row(meta_df,      fi)  for fi in frame_idxs[:T_IN]]

    pred_imgs_list, gt_imgs_list   = [], []
    pred_latlon_list, gt_latlon_list = [], []
    gt_meta_list = []

    for step in range(n_steps):
        tgt_fi = frame_idxs[T_IN + step]

        # 构造模型输入 ─────────────────────────────────────────────────────────
        imgs_in  = np.stack(window_imgs, axis=0)              # (T, H, W)
        imgs_in  = torch.from_numpy(imgs_in[:, None]).unsqueeze(0).to(device)  # (1,T,1,H,W)

        meta_arr  = np.stack(window_meta, axis=0)             # (T, 4)
        meta_norm = (meta_arr - META_MEAN) / META_STD
        meta_in   = torch.from_numpy(meta_norm).unsqueeze(0).to(device)       # (1,T,4)

        # 模型前向（v2：scalar head 输出绝对归一化 lat/lon）────────────────────
        pred_img_t, pred_latlon_norm_t = model(imgs_in, meta_in)
        pred_img_np        = pred_img_t.squeeze().cpu().numpy()              # (H, W)
        pred_latlon_norm   = pred_latlon_norm_t.squeeze().cpu().numpy()      # (2,)

        # 反归一化：绝对坐标
        pred_lat = float(pred_latlon_norm[0] * META_STD[0] + META_MEAN[0])
        pred_lon = float(pred_latlon_norm[1] * META_STD[1] + META_MEAN[1])

        # 真实数据 ─────────────────────────────────────────────────────────────
        gt_img_np = read_frame(zarr_store, tgt_fi)
        gt_meta_t = meta_row(meta_df, tgt_fi)

        pred_imgs_list.append(pred_img_np)
        gt_imgs_list.append(gt_img_np)
        pred_latlon_list.append([pred_lat, pred_lon])
        gt_latlon_list.append([gt_meta_t[0], gt_meta_t[1]])
        gt_meta_list.append(gt_meta_t)

        # 滑动窗口：预测图像 + 预测位置滚入
        window_imgs.pop(0)
        window_imgs.append(pred_img_np)

        next_meta = np.array([pred_lat, pred_lon,
                               gt_meta_t[2], gt_meta_t[3]], dtype=np.float32)
        window_meta.pop(0)
        window_meta.append(next_meta)

    return {
        "pred_imgs":   np.stack(pred_imgs_list,   axis=0),
        "gt_imgs":     np.stack(gt_imgs_list,     axis=0),
        "pred_latlon": np.array(pred_latlon_list, dtype=np.float32),
        "gt_latlon":   np.array(gt_latlon_list,   dtype=np.float32),
        "gt_meta":     np.array(gt_meta_list,     dtype=np.float32),
        "step_range":  list(range(T_IN + 1, T_IN + 1 + n_steps)),
    }


# ── 可视化 ────────────────────────────────────────────────────────────────────

def visualize(
    results: dict,
    typhoon_id: str,
    frame_idxs: list[int],
    meta_df: pd.DataFrame,
    zarr_store,
    out_path: Path | None,
    show: bool,
) -> None:
    try:
        import matplotlib
        if not show:
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.gridspec as gridspec
    except ImportError:
        print("matplotlib not installed: pip install matplotlib")
        return

    pred_imgs   = results["pred_imgs"]
    gt_imgs     = results["gt_imgs"]
    pred_latlon = results["pred_latlon"]
    gt_latlon   = results["gt_latlon"]
    steps       = results["step_range"]
    S = len(steps)

    # 均匀选最多 8 步展示
    display_indices = np.round(np.linspace(0, S - 1, min(S, 8))).astype(int)
    n_display = len(display_indices)

    def to_bt(norm_img):
        return norm_img * BT_STD + BT_MEAN

    vmin = to_bt(gt_imgs).min()
    vmax = to_bt(gt_imgs).max()

    fig_w = max(14, n_display * 2.2 + 2)
    fig = plt.figure(figsize=(fig_w, 14), constrained_layout=False)
    fig.suptitle(
        f"Typhoon {typhoon_id}  |  TyphoonTransformer_v2  [Autoregressive] Multi-step Prediction\n"
        f"Input: frames 1–{T_IN}  →  Predicted: frames {T_IN+1}–{T_IN+S}  "
        f"({S} steps total, {n_display} displayed)",
        fontsize=13, y=0.99,
    )

    gs_top = gridspec.GridSpec(
        3, n_display + 1,
        figure=fig, top=0.92, bottom=0.38,
        hspace=0.08, wspace=0.04,
        width_ratios=[1] * n_display + [0.04],
    )
    gs_bot = gridspec.GridSpec(1, 1, figure=fig, top=0.33, bottom=0.05)

    im_ref = err_ref = None

    for col, di in enumerate(display_indices):
        step_label = f"t+{steps[di]}"
        pred_bt = to_bt(pred_imgs[di])
        gt_bt   = to_bt(gt_imgs[di])
        err     = np.abs(pred_bt - gt_bt)

        for row, (data, cmap, vlo, vhi) in enumerate([
            (pred_bt, "RdBu_r", vmin, vmax),
            (gt_bt,   "RdBu_r", vmin, vmax),
            (err,     "hot_r",  0,    err.max() + 1e-6),
        ]):
            ax = fig.add_subplot(gs_top[row, col])
            im = ax.imshow(data, cmap=cmap, vmin=vlo, vmax=vhi,
                           interpolation="nearest", aspect="auto")
            if row == 0 and col == 0: im_ref  = im
            if row == 2 and col == 0: err_ref = im
            ax.set_xticks([]); ax.set_yticks([])
            if row == 0: ax.set_title(step_label, fontsize=9)
            if col == 0: ax.set_ylabel(["Pred", "GT", "|Pred-GT|"][row], fontsize=8)

    if im_ref  is not None: plt.colorbar(im_ref,  cax=fig.add_subplot(gs_top[0:2, n_display]), label="BT (K)")
    if err_ref is not None: plt.colorbar(err_ref, cax=fig.add_subplot(gs_top[2,   n_display]), label="|Error| (K)")

    # ── 轨迹图 ────────────────────────────────────────────────────────────────
    ax_track = fig.add_subplot(gs_bot[0, 0])

    init_lats = [meta_row(meta_df, fi)[0] for fi in frame_idxs[:T_IN]]
    init_lons = [meta_row(meta_df, fi)[1] for fi in frame_idxs[:T_IN]]
    ax_track.plot(init_lons, init_lats, "s--", color="steelblue",
                  linewidth=1.2, markersize=5, label="Input (GT)", zorder=3)
    ax_track.plot(gt_latlon[:, 1], gt_latlon[:, 0], "o-",  color="forestgreen",
                  linewidth=1.5, markersize=4, label="GT track",   zorder=4)
    ax_track.plot(pred_latlon[:, 1], pred_latlon[:, 0], "^--", color="tomato",
                  linewidth=1.5, markersize=4, label="Pred track",  zorder=4)

    for di in display_indices:
        ax_track.annotate(
            f"t+{steps[di]}",
            xy=(gt_latlon[di, 1], gt_latlon[di, 0]),
            fontsize=6, color="forestgreen",
            xytext=(3, 3), textcoords="offset points",
        )

    err_lines = []
    for di in display_indices:
        dlat = pred_latlon[di, 0] - gt_latlon[di, 0]
        dlon = pred_latlon[di, 1] - gt_latlon[di, 1]
        dist = np.sqrt(dlat**2 + dlon**2) * 111.0
        err_lines.append(f"t+{steps[di]:2d}: Δlat={dlat:+.2f}°  Δlon={dlon:+.2f}°  (~{dist:.0f} km)")

    ax_track.set_xlabel("Longitude (deg E)", fontsize=9)
    ax_track.set_ylabel("Latitude (deg N)",  fontsize=9)
    ax_track.set_title("Track: TF-v2 Autoregressive vs Ground Truth", fontsize=10)
    ax_track.legend(fontsize=8, loc="best")
    ax_track.grid(True, linewidth=0.4, alpha=0.5)
    ax_track.text(
        1.02, 0.98, "\n".join(err_lines),
        transform=ax_track.transAxes,
        fontsize=7, verticalalignment="top", fontfamily="monospace",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="lightyellow", alpha=0.8),
    )

    # 误差内嵌折线图
    ax_err = ax_track.inset_axes([0.01, 0.01, 0.35, 0.38])
    xs = list(range(1, S + 1))
    ax_err.plot(xs, np.abs(pred_latlon[:, 0] - gt_latlon[:, 0]), color="tomato",    linewidth=1.2, label="|Δlat|")
    ax_err.plot(xs, np.abs(pred_latlon[:, 1] - gt_latlon[:, 1]), color="steelblue", linewidth=1.2, label="|Δlon|")
    ax_err.set_xlabel("Step", fontsize=6)
    ax_err.set_ylabel("Error (deg)", fontsize=6)
    ax_err.set_title("Step-by-step error", fontsize=7)
    ax_err.tick_params(labelsize=6)
    ax_err.legend(fontsize=6)
    ax_err.grid(True, linewidth=0.3, alpha=0.4)

    fig.subplots_adjust(left=0.04, right=0.92, top=0.97, bottom=0.03)

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        print(f"Figure saved: {out_path}")
    if show:
        plt.show()
    plt.close(fig)


# ── CLI ───────────────────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="inference_v2",
        description="TyphoonTransformer_v2 自回归推理与可视化",
    )
    p.add_argument("--benchmark-dir", type=Path,
                   default=PROJECT_ROOT / "data" / "benchmark" / "typhoon_prediction")
    p.add_argument("--ckpt-dir",    type=Path,
                   default=PROJECT_ROOT / "models" / "checkpoints")
    p.add_argument("--typhoon-id",  type=str, default=None)
    p.add_argument("--start-frame", type=int, default=0)
    p.add_argument("--max-steps",   type=int, default=24)
    p.add_argument("--out",         type=Path, default=None)
    p.add_argument("--no-show",     action="store_true")
    p.add_argument("--device",      default="auto")
    return p


def resolve_device(arg: str) -> torch.device:
    if arg == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        try:
            if torch.backends.mps.is_available():
                return torch.device("mps")
        except AttributeError:
            pass
        return torch.device("cpu")
    return torch.device(arg)


def main() -> None:
    args   = build_parser().parse_args()
    device = resolve_device(args.device)
    print(f"Device: {device}")

    cfg_path = args.benchmark_dir / "config.yaml"
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)
    zarr_path = Path(cfg["processed_dir"]) / "images.zarr"

    meta_full = pd.read_parquet(args.benchmark_dir / "train.parquet")
    meta_df   = meta_full.set_index("frame_idx")

    # 选台风
    if args.typhoon_id is not None:
        tid = args.typhoon_id
        if tid not in meta_full["typhoon_id"].values:
            print(f"Error: typhoon_id '{tid}' not found in train.parquet"); sys.exit(1)
    else:
        lengths = meta_full.groupby("typhoon_id").size()
        tid = lengths.idxmax()
        print(f"自动选择最长台风：{tid}（{lengths[tid]} 帧）")

    grp        = meta_full[meta_full["typhoon_id"] == tid].sort_values("frame_idx")
    frame_idxs = grp["frame_idx"].tolist()[args.start_frame:]
    if len(frame_idxs) < T_IN + 1:
        print(f"Error: start_frame={args.start_frame} 后序列只有 {len(frame_idxs)} 帧"); sys.exit(1)

    total_pred = min(len(frame_idxs) - T_IN, args.max_steps)
    print(f"台风 {tid}: {len(frame_idxs)} 帧（起始偏移 {args.start_frame}），预测 {total_pred} 步")

    zarr_store = load_zarr(zarr_path)
    model      = load_model_v2(args.ckpt_dir, device)

    print("开始自回归推理（预测帧滚入窗口）...")
    results = autoregressive_predict(
        model, zarr_store, meta_df, frame_idxs, device, max_steps=args.max_steps
    )

    # 打印逐步误差表
    S = len(results["step_range"])
    print(f"\n{'Step':>4}  {'GT lat':>9}  {'GT lon':>9}  "
          f"{'Pred lat':>9}  {'Pred lon':>9}  {'Δlat':>7}  {'Δlon':>7}  {'dist km':>8}")
    print("─" * 80)
    for i, step in enumerate(results["step_range"]):
        glat, glon = results["gt_latlon"][i]
        plat, plon = results["pred_latlon"][i]
        dlat = plat - glat; dlon = plon - glon
        dist = np.sqrt(dlat**2 + dlon**2) * 111.0
        print(f"{step:>4}  {glat:>9.3f}  {glon:>9.3f}  "
              f"{plat:>9.3f}  {plon:>9.3f}  {dlat:>+7.3f}  {dlon:>+7.3f}  {dist:>8.1f}")
    print("─" * 80)
    print(f"Mean |Δlat|={np.abs(results['pred_latlon'][:,0]-results['gt_latlon'][:,0]).mean():.3f}°  "
          f"|Δlon|={np.abs(results['pred_latlon'][:,1]-results['gt_latlon'][:,1]).mean():.3f}°  "
          f"steps={S}")
    img_mse  = np.mean((results["pred_imgs"] - results["gt_imgs"])**2)
    img_rmse = np.sqrt(img_mse) * BT_STD
    print(f"Image MSE(norm)={img_mse:.4f}  RMSE={img_rmse:.2f} K")

    # 输出路径
    out_path = args.out
    if out_path is None:
        out_path = PROJECT_ROOT / "figures" / f"demo_autoregressive_v2_{tid}_s{args.start_frame}.png"

    show = not args.no_show
    visualize(results, tid, frame_idxs, meta_df, zarr_store, out_path, show)


if __name__ == "__main__":
    main()
