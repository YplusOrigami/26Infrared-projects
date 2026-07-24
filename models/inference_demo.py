#!/usr/bin/env python3
"""
inference_demo.py -- Autoregressive multi-step inference & visualization

Select a typhoon sequence, use the first 6 frames as input, and autoregressively
predict all subsequent frames. Display predicted images / track vs. ground truth.

Usage
-----
  python models/inference_demo.py                         # ConvLSTM, auto-select longest typhoon
  python models/inference_demo.py --model transformer     # Transformer
  python models/inference_demo.py --typhoon-id 201109     # specific typhoon
  python models/inference_demo.py --max-steps 18          # predict up to 18 steps
  python models/inference_demo.py --out figures/demo.png  # save figure
  python models/inference_demo.py --no-show               # headless mode
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# ── 归一化常量（与训练代码保持一致）─────────────────────────────────────────
BT_MEAN  = 250.0
BT_STD   = 30.0
META_MEAN = np.array([20.0, 140.0, 990.0,  30.0], dtype=np.float32)
META_STD  = np.array([10.0,  20.0,  15.0,  20.0], dtype=np.float32)

T_IN = 6   # 输入帧数（与训练配置一致）


# ── 数据加载辅助函数 ──────────────────────────────────────────────────────────

def load_zarr(zarr_path: Path):
    import zarr
    store = zarr.open(str(zarr_path))
    if hasattr(store, "oindex"):
        return store
    return zarr.open_array(str(zarr_path), mode="r")


def read_frame(zarr_store, fi: int) -> np.ndarray:
    """Return normalized single frame (H, W) float32."""
    if hasattr(zarr_store, "oindex"):
        raw = np.asarray(zarr_store[fi, 0]).astype(np.float32)
    else:
        raw = np.asarray(zarr_store.oindex[fi, 0]).astype(np.float32)
    return (raw - BT_MEAN) / BT_STD


def meta_row(meta_df: pd.DataFrame, fi: int) -> np.ndarray:
    """Return raw (unnormalized) scalars [lat, lon, pressure, wind]."""
    r = meta_df.loc[fi]
    return np.array([r["lat"], r["lon"], r["pressure"], r["wind"]], dtype=np.float32)


# ── 模型加载 ──────────────────────────────────────────────────────────────────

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
        raise FileNotFoundError(f"Checkpoint not found: {ckpt}\n"
                                f"Run training first or specify --ckpt-dir.")
    model.load_state_dict(torch.load(ckpt, map_location=device))
    model.eval()
    print(f"Loaded {model_name} checkpoint: {ckpt}")
    return model


# ── 自回归推理 ────────────────────────────────────────────────────────────────

@torch.no_grad()
def autoregressive_predict(
    model: nn.Module,
    zarr_store,
    meta_df: pd.DataFrame,
    frame_idxs: list[int],   # full typhoon frame_idx list
    device: torch.device,
    max_steps: int | None = None,
) -> dict:
    """
    Use the first T_IN frames as input and autoregressively predict all
    subsequent frames (or up to max_steps steps).

    Returns
    -------
    dict with keys:
        pred_imgs    : np.ndarray (S, H, W)  predicted images (normalized)
        gt_imgs      : np.ndarray (S, H, W)  ground-truth images (normalized)
        pred_latlon  : np.ndarray (S, 2)     predicted track (degrees)
        gt_latlon    : np.ndarray (S, 2)     ground-truth track (degrees)
        gt_meta      : np.ndarray (S, 4)     ground-truth scalars [lat,lon,P,wind]
        step_range   : list                  step indices (starting from T_IN+1)
    """
    total = len(frame_idxs)
    if total < T_IN + 1:
        raise ValueError(f"Sequence too short ({total} frames); need at least {T_IN + 1}.")

    n_steps = total - T_IN
    if max_steps is not None:
        n_steps = min(n_steps, max_steps)

    # Initialize sliding window: first T_IN frames (normalized images + scalars)
    window_imgs = [read_frame(zarr_store, fi) for fi in frame_idxs[:T_IN]]  # list of (H, W)
    window_meta = [meta_row(meta_df, fi)       for fi in frame_idxs[:T_IN]]  # list of (4,)

    # 当前已知位置（用于累计轨迹）
    cur_lat = meta_row(meta_df, frame_idxs[T_IN - 1])[0]
    cur_lon = meta_row(meta_df, frame_idxs[T_IN - 1])[1]

    pred_imgs_list   = []
    gt_imgs_list     = []
    pred_latlon_list = []
    gt_latlon_list   = []
    gt_meta_list     = []

    H, W = window_imgs[0].shape

    for step in range(n_steps):
        tgt_fi = frame_idxs[T_IN + step]

        # ── 构造模型输入 ──────────────────────────────────────────────────
        imgs_in = np.stack(window_imgs, axis=0)          # (T, H, W)
        imgs_in = torch.from_numpy(imgs_in[:, None]).unsqueeze(0).to(device)  # (1, T, 1, H, W)

        meta_arr = np.stack(window_meta, axis=0)         # (T, 4)
        meta_norm = (meta_arr - META_MEAN) / META_STD
        meta_in  = torch.from_numpy(meta_norm).unsqueeze(0).to(device)  # (1, T, 4)

        # ── 模型前向 ─────────────────────────────────────────────────────
        pred_img_t, pred_delta_t = model(imgs_in, meta_in)
        pred_img_np = pred_img_t.squeeze().cpu().numpy()     # (H, W) 归一化空间
        delta_np    = pred_delta_t.squeeze().cpu().numpy()   # (2,) 归一化 Δ(lat,lon)

        # 还原 Δ(lat,lon) 到度
        delta_deg = delta_np * META_STD[:2]   # [Δlat, Δlon] in degrees
        pred_lat  = cur_lat + delta_deg[0]
        pred_lon  = cur_lon + delta_deg[1]

        # ── 真实数据 ─────────────────────────────────────────────────────
        gt_img_np = read_frame(zarr_store, tgt_fi)          # (H, W) 归一化空间
        gt_meta_t = meta_row(meta_df, tgt_fi)               # (4,) 未归一化

        pred_imgs_list.append(pred_img_np)
        gt_imgs_list.append(gt_img_np)
        pred_latlon_list.append([pred_lat, pred_lon])
        gt_latlon_list.append([gt_meta_t[0], gt_meta_t[1]])
        gt_meta_list.append(gt_meta_t)

        # ── 滑动窗口：用预测图像 + 预测位置替换最旧一帧 ─────────────────
        window_imgs.pop(0)
        window_imgs.append(pred_img_np)

        # 元数据：lat/lon 用预测值，pressure/wind 用真实值（无法预测时退化到前值）
        next_meta = np.array([pred_lat, pred_lon,
                               gt_meta_t[2], gt_meta_t[3]], dtype=np.float32)
        window_meta.pop(0)
        window_meta.append(next_meta)

        cur_lat, cur_lon = pred_lat, pred_lon

    return {
        "pred_imgs":   np.stack(pred_imgs_list,   axis=0),
        "gt_imgs":     np.stack(gt_imgs_list,     axis=0),
        "pred_latlon": np.array(pred_latlon_list, dtype=np.float32),
        "gt_latlon":   np.array(gt_latlon_list,   dtype=np.float32),
        "gt_meta":     np.array(gt_meta_list,     dtype=np.float32),
        "step_range":  list(range(T_IN + 1, T_IN + 1 + n_steps)),
    }


# ── 滑动窗口推理（每步用前 T_IN 帧真实数据）────────────────────────────────────

@torch.no_grad()
def sliding_window_predict(
    model: nn.Module,
    zarr_store,
    meta_df: pd.DataFrame,
    frame_idxs: list[int],
    device: torch.device,
    max_steps: int | None = None,
) -> dict:
    """
    At each step t, use the T_IN real frames immediately before t as input
    (i.e. frames [t-T_IN, ..., t-1]).  No predicted frames are fed back.

    This isolates single-step prediction quality from autoregressive error
    accumulation, serving as an upper-bound reference for mode 1.

    Returns the same dict structure as autoregressive_predict.
    """
    total = len(frame_idxs)
    if total < T_IN + 1:
        raise ValueError(f"Sequence too short ({total} frames); need at least {T_IN + 1}.")

    n_steps = total - T_IN
    if max_steps is not None:
        n_steps = min(n_steps, max_steps)

    pred_imgs_list   = []
    gt_imgs_list     = []
    pred_latlon_list = []
    gt_latlon_list   = []
    gt_meta_list     = []

    for step in range(n_steps):
        in_idxs = frame_idxs[step : step + T_IN]
        tgt_fi  = frame_idxs[step + T_IN]

        imgs_in = np.stack([read_frame(zarr_store, fi) for fi in in_idxs], axis=0)
        imgs_in = torch.from_numpy(imgs_in[:, None]).unsqueeze(0).to(device)  # (1,T,1,H,W)

        meta_arr  = np.stack([meta_row(meta_df, fi) for fi in in_idxs], axis=0)
        meta_norm = (meta_arr - META_MEAN) / META_STD
        meta_in   = torch.from_numpy(meta_norm).unsqueeze(0).to(device)       # (1,T,4)

        pred_img_t, pred_delta_t = model(imgs_in, meta_in)
        pred_img_np = pred_img_t.squeeze().cpu().numpy()
        delta_np    = pred_delta_t.squeeze().cpu().numpy()

        # Reconstruct absolute lat/lon from last real frame + predicted delta
        cur_lat = meta_arr[-1, 0]
        cur_lon = meta_arr[-1, 1]
        delta_deg = delta_np * META_STD[:2]
        pred_lat  = cur_lat + delta_deg[0]
        pred_lon  = cur_lon + delta_deg[1]

        gt_img_np = read_frame(zarr_store, tgt_fi)
        gt_meta_t = meta_row(meta_df, tgt_fi)

        pred_imgs_list.append(pred_img_np)
        gt_imgs_list.append(gt_img_np)
        pred_latlon_list.append([pred_lat, pred_lon])
        gt_latlon_list.append([gt_meta_t[0], gt_meta_t[1]])
        gt_meta_list.append(gt_meta_t)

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
    model_name: str,
    frame_idxs: list[int],
    meta_df: pd.DataFrame,
    zarr_store,
    out_path: Path | None,
    show: bool,
    mode_label: str = "Autoregressive",
) -> None:
    try:
        import matplotlib
        if not show:
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.gridspec as gridspec
    except ImportError:
        print("matplotlib not installed. pip install matplotlib")
        return

    pred_imgs   = results["pred_imgs"]      # (S, H, W) 归一化空间
    gt_imgs     = results["gt_imgs"]
    pred_latlon = results["pred_latlon"]    # (S, 2)
    gt_latlon   = results["gt_latlon"]
    gt_meta     = results["gt_meta"]        # (S, 4)
    steps       = results["step_range"]
    S = len(steps)

    # 选择展示哪些步骤（均匀抽取最多 8 步，避免图太宽）
    display_indices = np.round(np.linspace(0, S - 1, min(S, 8))).astype(int)

    # ── 图像还原为亮温 K（用于显示）────────────────────────────────────────
    def to_bt(norm_img):
        return norm_img * BT_STD + BT_MEAN

    # 统一色域：取真实帧的全局范围
    vmin = to_bt(gt_imgs).min()
    vmax = to_bt(gt_imgs).max()

    n_display = len(display_indices)
    fig_w = max(14, n_display * 2.2 + 2)

    # 布局：行 0 = 预测图像，行 1 = 真实图像，行 2 = 误差图，行 3 = 轨迹
    fig = plt.figure(figsize=(fig_w, 14), constrained_layout=False)
    fig.suptitle(
        f"Typhoon {typhoon_id}  |  {model_name.upper()}  [{mode_label}] Multi-step Prediction\n"
        f"Input: frames 1-{T_IN}  ->  Predicted: frames {T_IN+1}-{T_IN+S}  "
        f"({S} steps total, {n_display} displayed)",
        fontsize=13, y=0.99,
    )

    gs_top = gridspec.GridSpec(
        3, n_display + 1,
        figure=fig,
        top=0.92, bottom=0.38,
        hspace=0.08, wspace=0.04,
        width_ratios=[1] * n_display + [0.04],
    )
    gs_bot = gridspec.GridSpec(
        1, 1,
        figure=fig,
        top=0.33, bottom=0.05,
    )

    # Row labels
    row_labels = ["Pred", "GT", "|Pred-GT|"]

    im_ref = None
    err_ref = None
    axes_img = []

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
            axes_img.append(ax)
            im = ax.imshow(data, cmap=cmap, vmin=vlo, vmax=vhi,
                           interpolation="nearest", aspect="auto")
            if row == 2 and col == 0:
                err_ref = im
            elif row == 0 and col == 0:
                im_ref = im
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 0:
                ax.set_title(step_label, fontsize=9)
            if col == 0:
                ax.set_ylabel(row_labels[row], fontsize=8)

    # 色条
    cbar_ax1 = fig.add_subplot(gs_top[0:2, n_display])
    if im_ref is not None:
        plt.colorbar(im_ref, cax=cbar_ax1, label="BT (K)")
    cbar_ax2 = fig.add_subplot(gs_top[2, n_display])
    if err_ref is not None:
        plt.colorbar(err_ref, cax=cbar_ax2, label="|Error| (K)")

    # ── 轨迹图 ───────────────────────────────────────────────────────────────
    ax_track = fig.add_subplot(gs_bot[0, 0])

    # 输入帧的真实轨迹
    init_lats = [meta_row(meta_df, fi)[0] for fi in frame_idxs[:T_IN]]
    init_lons = [meta_row(meta_df, fi)[1] for fi in frame_idxs[:T_IN]]

    ax_track.plot(init_lons, init_lats, "s--", color="steelblue",
                  linewidth=1.2, markersize=5, label="Input frames (GT)", zorder=3)

    # Ground-truth future track
    ax_track.plot(gt_latlon[:, 1], gt_latlon[:, 0], "o-", color="forestgreen",
                  linewidth=1.5, markersize=4, label="GT track", zorder=4)

    # Predicted track
    ax_track.plot(pred_latlon[:, 1], pred_latlon[:, 0], "^--", color="tomato",
                  linewidth=1.5, markersize=4, label="Pred track", zorder=4)

    # 标注展示的步骤
    for di in display_indices:
        ax_track.annotate(
            f"t+{steps[di]}",
            xy=(gt_latlon[di, 1], gt_latlon[di, 0]),
            fontsize=6, color="forestgreen",
            xytext=(3, 3), textcoords="offset points",
        )

    # 数值误差文本（仅展示步骤）
    err_lines = []
    for di in display_indices:
        dlat = pred_latlon[di, 0] - gt_latlon[di, 0]
        dlon = pred_latlon[di, 1] - gt_latlon[di, 1]
        dist = np.sqrt(dlat**2 + dlon**2) * 111.0  # 粗估 km
        err_lines.append(f"t+{steps[di]:2d}: Δlat={dlat:+.2f}°  Δlon={dlon:+.2f}°  (~{dist:.0f} km)")

    ax_track.set_xlabel("Longitude (deg E)", fontsize=9)
    ax_track.set_ylabel("Latitude (deg N)", fontsize=9)
    ax_track.set_title("Track comparison: autoregressive prediction vs ground truth", fontsize=10)
    ax_track.legend(fontsize=8, loc="best")
    ax_track.grid(True, linewidth=0.4, alpha=0.5)

    # 在图右侧加误差统计
    textbox = "\n".join(err_lines)
    ax_track.text(
        1.02, 0.98, textbox,
        transform=ax_track.transAxes,
        fontsize=7, verticalalignment="top",
        fontfamily="monospace",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="lightyellow", alpha=0.8),
    )

    # ── 汇总误差曲线（插入轨迹图内部小图）────────────────────────────────────
    ax_err = ax_track.inset_axes([0.01, 0.01, 0.35, 0.38])
    lat_errs = np.abs(pred_latlon[:, 0] - gt_latlon[:, 0])
    lon_errs = np.abs(pred_latlon[:, 1] - gt_latlon[:, 1])
    xs = list(range(1, S + 1))
    ax_err.plot(xs, lat_errs, color="tomato",    linewidth=1.2, label="|Δlat|")
    ax_err.plot(xs, lon_errs, color="steelblue", linewidth=1.2, label="|Δlon|")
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
        prog="inference_demo",
        description="Autoregressive multi-step typhoon prediction inference and visualization",
    )
    p.add_argument("--model",       choices=["convlstm", "transformer"],
                   default="convlstm",
                   help="使用哪个模型的 checkpoint（默认 convlstm）")
    p.add_argument("--mode",        choices=["autoregressive", "sliding", "both"],
                   default="autoregressive",
                   help="推理模式：autoregressive=自回归（预测帧滚入窗口）；"
                        "sliding=每步用前 T_IN 帧真实数据预测；both=分别生成两张图")
    p.add_argument("--benchmark-dir", type=Path,
                   default=PROJECT_ROOT / "data" / "benchmark" / "typhoon_prediction")
    p.add_argument("--ckpt-dir",    type=Path,
                   default=PROJECT_ROOT / "models" / "checkpoints")
    p.add_argument("--typhoon-id",  type=str, default=None,
                   help="指定台风 ID（默认自动选最长序列）")
    p.add_argument("--start-frame", type=int, default=0,
                   help="在台风序列内从第几帧开始（0 = 序列开头）")
    p.add_argument("--max-steps",   type=int, default=24,
                   help="最多预测几步（默认 24 步，即 24h）")
    p.add_argument("--out",         type=Path, default=None,
                   help="输出图像路径；--mode both 时作为前缀，自动追加 _autoregressive/_sliding 后缀")
    p.add_argument("--no-show",     action="store_true",
                   help="不弹窗，只保存（适合无显示环境）")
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

    # ── 读取 config & 数据 ────────────────────────────────────────────────
    cfg_path = args.benchmark_dir / "config.yaml"
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)
    zarr_path = Path(cfg["processed_dir"]) / "images.zarr"

    meta_df = pd.read_parquet(args.benchmark_dir / "train.parquet")
    meta_df = meta_df.set_index("frame_idx")

    # 同时也加载完整 frame_idx 列表（用于选台风）
    meta_full = pd.read_parquet(args.benchmark_dir / "train.parquet")

    # ── 选台风 ───────────────────────────────────────────────────────────
    if args.typhoon_id is not None:
        tid = args.typhoon_id
        if tid not in meta_full["typhoon_id"].values:
            print(f"Error: typhoon_id '{tid}' not found in train.parquet")
            sys.exit(1)
    else:
        # 自动选最长序列
        lengths = meta_full.groupby("typhoon_id").size()
        tid = lengths.idxmax()
        print(f"自动选择最长台风：{tid}（{lengths[tid]} 帧）")

    grp = meta_full[meta_full["typhoon_id"] == tid].sort_values("frame_idx")
    frame_idxs = grp["frame_idx"].tolist()

    # 起始偏移
    start = args.start_frame
    if start + T_IN + 1 > len(frame_idxs):
        print(f"Error: start_frame={start} 过大，序列只有 {len(frame_idxs)} 帧")
        sys.exit(1)
    frame_idxs = frame_idxs[start:]

    total_pred = min(len(frame_idxs) - T_IN, args.max_steps)
    print(f"台风 {tid}: 共 {len(frame_idxs)} 帧（从偏移 {start} 起），"
          f"将预测 {total_pred} 步")

    # ── 加载 zarr & 模型 ─────────────────────────────────────────────────
    zarr_store = load_zarr(zarr_path)
    model = load_model(args.model, args.ckpt_dir, device)

    modes = ["autoregressive", "sliding"] if args.mode == "both" else [args.mode]

    for mode in modes:
        print(f"\n── 模式：{mode} ──")
        if mode == "autoregressive":
            print("开始自回归推理（预测帧滚入窗口）...")
            results = autoregressive_predict(
                model, zarr_store, meta_df, frame_idxs, device,
                max_steps=args.max_steps,
            )
            mode_label = "Autoregressive"
        else:
            print("开始滑动窗口推理（每步用前 T_IN 帧真实数据）...")
            results = sliding_window_predict(
                model, zarr_store, meta_df, frame_idxs, device,
                max_steps=args.max_steps,
            )
            mode_label = "Sliding Window (GT input)"

        # ── 打印逐步误差表 ────────────────────────────────────────────────
        print()
        print(f"{'Step':>4}  {'GT lat':>9}  {'GT lon':>9}  "
              f"{'Pred lat':>9}  {'Pred lon':>9}  "
              f"{'Δlat':>7}  {'Δlon':>7}  {'dist km':>8}")
        print("─" * 80)
        for i, step in enumerate(results["step_range"]):
            glat, glon = results["gt_latlon"][i]
            plat, plon = results["pred_latlon"][i]
            dlat = plat - glat
            dlon = plon - glon
            dist = np.sqrt(dlat**2 + dlon**2) * 111.0
            print(f"{step:>4}  {glat:>9.3f}  {glon:>9.3f}  "
                  f"{plat:>9.3f}  {plon:>9.3f}  "
                  f"{dlat:>+7.3f}  {dlon:>+7.3f}  {dist:>8.1f}")

        S = len(results["step_range"])
        mean_lat_err = np.abs(results["pred_latlon"][:,0] - results["gt_latlon"][:,0]).mean()
        mean_lon_err = np.abs(results["pred_latlon"][:,1] - results["gt_latlon"][:,1]).mean()
        img_mse      = np.mean((results["pred_imgs"] - results["gt_imgs"])**2)
        img_rmse     = np.sqrt(img_mse) * BT_STD
        print("─" * 80)
        print(f"Mean err: |Δlat|={mean_lat_err:.3f}°  |Δlon|={mean_lon_err:.3f}°  steps={S}")
        print(f"Image:    MSE(norm)={img_mse:.4f}  RMSE={img_rmse:.2f} K")

        # ── 可视化 ────────────────────────────────────────────────────────
        show = not args.no_show
        if args.out is None:
            if args.no_show:
                continue
            out_path = (PROJECT_ROOT / "figures" /
                        f"inference_{args.model}_{tid}_s{start}_{mode}.png")
        elif args.mode == "both":
            stem = args.out.stem
            out_path = args.out.with_name(f"{stem}_{mode}{args.out.suffix}")
        else:
            out_path = args.out

        visualize(results, tid, args.model, frame_idxs, meta_df,
                  zarr_store, out_path, show, mode_label=mode_label)


if __name__ == "__main__":
    main()
