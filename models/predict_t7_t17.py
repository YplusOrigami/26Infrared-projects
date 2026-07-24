#!/usr/bin/env python3
"""
predict_t7_t17.py -- TyphoonTransformer_v2 自回归预测 t+7 ~ t+17

以前 6 帧（t+1~t+6）为输入，自回归滚动预测 11 步（t+7~t+17），
图中展示全部 11 帧预测结果（不降采样）。

Usage
-----
  python models/predict_t7_t17.py                         # 自动选最长台风
  python models/predict_t7_t17.py --typhoon-id 200514
  python models/predict_t7_t17.py --start-frame 20        # 序列内起始帧偏移
  python models/predict_t7_t17.py --out figures/pred_t7_t17.png
  python models/predict_t7_t17.py --no-show               # headless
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

BT_MEAN   = 250.0
BT_STD    = 30.0
META_MEAN = np.array([20.0, 140.0, 990.0, 30.0], dtype=np.float32)
META_STD  = np.array([10.0,  20.0,  15.0, 20.0], dtype=np.float32)

T_IN    = 6    # 输入窗口帧数
N_PRED  = 11   # 预测步数：t+7 ~ t+17

# 方案三：自回归时向预测帧注入微量噪声，防止 std 持续衰减
# 噪声强度以真实帧 std（~0.94）和预测帧 std 的差值比例计算，
# 等效于把预测帧的 std 补回到真实帧水平
NOISE_STD_TARGET = 0.940   # 真实帧典型 std（归一化空间）


# ── 数据辅助 ──────────────────────────────────────────────────────────────────

def load_zarr(zarr_path: Path):
    import zarr
    store = zarr.open(str(zarr_path))
    return store if hasattr(store, "oindex") else zarr.open_array(str(zarr_path), mode="r")


def read_frame(zarr_store, fi: int) -> np.ndarray:
    if hasattr(zarr_store, "oindex"):
        raw = np.asarray(zarr_store[fi, 0]).astype(np.float32)
    else:
        raw = np.asarray(zarr_store.oindex[fi, 0]).astype(np.float32)
    return (raw - BT_MEAN) / BT_STD


def meta_row(meta_df: pd.DataFrame, fi: int) -> np.ndarray:
    r = meta_df.loc[fi]
    return np.array([r["lat"], r["lon"], r["pressure"], r["wind"]], dtype=np.float32)


# ── 模型加载 ──────────────────────────────────────────────────────────────────

def load_model(ckpt_dir: Path, device: torch.device) -> TyphoonTransformer_v2:
    ckpt = ckpt_dir / "transformer_v2_best.pt"
    if not ckpt.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt}")
    model = TyphoonTransformer_v2(img_hw=(256, 256), dim=64, n_heads=4).to(device)
    model.load_state_dict(torch.load(ckpt, map_location=device))
    model.eval()
    n = sum(p.numel() for p in model.parameters())
    print(f"Loaded: {ckpt}  ({n:,} params)")
    return model


# ── 自回归推理 ────────────────────────────────────────────────────────────────

@torch.no_grad()
def predict(
    model: TyphoonTransformer_v2,
    zarr_store,
    meta_df: pd.DataFrame,
    frame_idxs: list[int],   # 从起始偏移后的完整序列
    device: torch.device,
) -> dict:
    """
    输入：frame_idxs[0:T_IN] 作为初始窗口
    输出：自回归预测 N_PRED 步（t+7 ~ t+17）

    Returns dict:
        pred_imgs    (N_PRED, H, W)  归一化
        gt_imgs      (N_PRED, H, W)
        input_imgs   (T_IN,   H, W)  输入帧（归一化）
        pred_latlon  (N_PRED, 2)     度
        gt_latlon    (N_PRED, 2)
        gt_meta      (N_PRED, 4)
        steps        list[int]       [7, 8, ..., 17]
    """
    if len(frame_idxs) < T_IN + N_PRED:
        raise ValueError(f"序列长度 {len(frame_idxs)} 不足 T_IN+N_PRED={T_IN + N_PRED}")

    # 保存输入帧用于可视化
    input_imgs = np.stack([read_frame(zarr_store, fi) for fi in frame_idxs[:T_IN]], axis=0)

    window_imgs = list(input_imgs)                              # 可变滑动窗口
    window_meta = [meta_row(meta_df, fi) for fi in frame_idxs[:T_IN]]

    pred_imgs_list, gt_imgs_list   = [], []
    pred_latlon_list, gt_latlon_list = [], []
    gt_meta_list = []

    for step in range(N_PRED):
        tgt_fi = frame_idxs[T_IN + step]

        imgs_in = np.stack(window_imgs, axis=0)                           # (T, H, W)
        imgs_t  = torch.from_numpy(imgs_in[:, None]).unsqueeze(0).to(device)  # (1,T,1,H,W)

        meta_arr  = np.stack(window_meta, axis=0)
        meta_norm = (meta_arr - META_MEAN) / META_STD
        meta_t    = torch.from_numpy(meta_norm).unsqueeze(0).to(device)   # (1,T,4)

        pred_img_t, pred_ll_t = model(imgs_t, meta_t)
        pred_img_np = pred_img_t.squeeze().cpu().numpy()                  # (H, W)
        pred_ll_np  = pred_ll_t.squeeze().cpu().numpy()                   # (2,)

        # 绝对归一化 → 度
        pred_lat = float(pred_ll_np[0] * META_STD[0] + META_MEAN[0])
        pred_lon = float(pred_ll_np[1] * META_STD[1] + META_MEAN[1])

        gt_img_np = read_frame(zarr_store, tgt_fi)
        gt_meta_t = meta_row(meta_df, tgt_fi)

        pred_imgs_list.append(pred_img_np)
        gt_imgs_list.append(gt_img_np)
        pred_latlon_list.append([pred_lat, pred_lon])
        gt_latlon_list.append([gt_meta_t[0], gt_meta_t[1]])
        gt_meta_list.append(gt_meta_t)

        # 方案三：噪声注入——补偿 MSE 导致的 std 衰减
        # 只在滚入窗口的帧上注入；保存给用户的 pred_img 用原始输出（不含噪声）
        cur_std = float(pred_img_np.std()) + 1e-8
        noise_scale = max(0.0, NOISE_STD_TARGET**2 - cur_std**2) ** 0.5
        pred_for_window = pred_img_np + np.random.randn(*pred_img_np.shape).astype(np.float32) * noise_scale

        window_imgs.pop(0);  window_imgs.append(pred_for_window)
        window_meta.pop(0);  window_meta.append(
            np.array([pred_lat, pred_lon, gt_meta_t[2], gt_meta_t[3]], dtype=np.float32)
        )

    return {
        "input_imgs":  input_imgs,
        "pred_imgs":   np.stack(pred_imgs_list,   axis=0),
        "gt_imgs":     np.stack(gt_imgs_list,     axis=0),
        "pred_latlon": np.array(pred_latlon_list, dtype=np.float32),
        "gt_latlon":   np.array(gt_latlon_list,   dtype=np.float32),
        "gt_meta":     np.array(gt_meta_list,     dtype=np.float32),
        "steps":       list(range(T_IN + 1, T_IN + 1 + N_PRED)),   # [7..17]
    }


# ── 可视化 ────────────────────────────────────────────────────────────────────

def visualize(
    results: dict,
    typhoon_id: str,
    frame_idxs: list[int],
    meta_df: pd.DataFrame,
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
        print("pip install matplotlib"); return

    pred_imgs   = results["pred_imgs"]    # (11, H, W)
    gt_imgs     = results["gt_imgs"]
    input_imgs  = results["input_imgs"]   # (6,  H, W)
    pred_latlon = results["pred_latlon"]
    gt_latlon   = results["gt_latlon"]
    steps       = results["steps"]        # [7..17]

    def to_bt(x): return x * BT_STD + BT_MEAN

    # 统一色域（含输入帧）
    all_bt = to_bt(np.concatenate([input_imgs, gt_imgs], axis=0))
    vmin, vmax = all_bt.min(), all_bt.max()

    # ── 图像面板：4 行（input / pred / GT / |err|）× (T_IN + N_PRED + 1) 列 ──
    # 展示输入帧 + 全部 11 步预测，共 6+11=17 列
    n_input = T_IN          # 6
    n_pred  = N_PRED        # 11
    n_cols  = n_input + n_pred  # 17

    fig_w = max(20, n_cols * 1.55 + 1.0)
    fig   = plt.figure(figsize=(fig_w, 13))
    fig.suptitle(
        f"Typhoon {typhoon_id}  |  TyphoonTransformer_v2  —  Autoregressive t+7 ~ t+17  [噪声补偿]\n"
        f"Left {n_input} cols: input frames (t+1~t+{n_input})  |  "
        f"Right {n_pred} cols: predicted vs GT (t+7~t+17)",
        fontsize=12, y=0.995,
    )

    # 顶部图像区：4 行 × n_cols 列 + 1 colorbar 列
    gs_img = gridspec.GridSpec(
        4, n_cols + 1,
        figure=fig, top=0.95, bottom=0.35,
        hspace=0.06, wspace=0.03,
        width_ratios=[1] * n_cols + [0.04],
    )
    gs_bot = gridspec.GridSpec(1, 1, figure=fig, top=0.30, bottom=0.04)

    row_labels = ["Input", "Pred", "GT", "|Pred−GT|"]
    im_ref = err_ref = None

    # 输入帧（第 0 行）
    for c in range(n_input):
        ax = fig.add_subplot(gs_img[0, c])
        im = ax.imshow(to_bt(input_imgs[c]), cmap="RdBu_r",
                       vmin=vmin, vmax=vmax, interpolation="nearest", aspect="auto")
        if c == 0:
            im_ref = im
            ax.set_ylabel("Input", fontsize=8)
        ax.set_title(f"t+{c+1}", fontsize=8)
        ax.set_xticks([]); ax.set_yticks([])

    # 预测帧 / GT / 误差（第 1-3 行，从第 n_input 列开始）
    for i in range(n_pred):
        col     = n_input + i
        pred_bt = to_bt(pred_imgs[i])
        gt_bt   = to_bt(gt_imgs[i])
        err     = np.abs(pred_bt - gt_bt)

        for row, (data, cmap, vlo, vhi) in enumerate([
            (pred_bt, "RdBu_r", vmin, vmax),
            (gt_bt,   "RdBu_r", vmin, vmax),
            (err,     "hot_r",  0,    err.max() + 1e-6),
        ], start=1):
            ax = fig.add_subplot(gs_img[row, col])
            im = ax.imshow(data, cmap=cmap, vmin=vlo, vmax=vhi,
                           interpolation="nearest", aspect="auto")
            if row == 1 and i == 0: ax.set_ylabel("Pred", fontsize=8)
            if row == 2 and i == 0: ax.set_ylabel("GT",   fontsize=8)
            if row == 3 and i == 0:
                ax.set_ylabel("|Pred−GT|", fontsize=8)
                err_ref = im
            if row == 1: ax.set_title(f"t+{steps[i]}", fontsize=8)
            ax.set_xticks([]); ax.set_yticks([])

    # 输入区下方留空（行 1-3，列 0 ~ n_input-1）
    for row in range(1, 4):
        for c in range(n_input):
            ax = fig.add_subplot(gs_img[row, c])
            ax.set_visible(False)

    # 色条
    cax1 = fig.add_subplot(gs_img[0:3, n_cols])
    if im_ref  is not None: plt.colorbar(im_ref,  cax=cax1, label="BT (K)")
    cax2 = fig.add_subplot(gs_img[3,   n_cols])
    if err_ref is not None: plt.colorbar(err_ref, cax=cax2, label="|Error| (K)")

    # ── 底部：轨迹 + 误差折线 ─────────────────────────────────────────────────
    ax_t = fig.add_subplot(gs_bot[0, 0])

    init_lats = [meta_row(meta_df, fi)[0] for fi in frame_idxs[:T_IN]]
    init_lons = [meta_row(meta_df, fi)[1] for fi in frame_idxs[:T_IN]]
    ax_t.plot(init_lons, init_lats, "s--", color="steelblue",
              lw=1.2, ms=5, label=f"Input t+1~t+{T_IN} (GT)", zorder=3)
    ax_t.plot(gt_latlon[:, 1], gt_latlon[:, 0], "o-", color="forestgreen",
              lw=1.5, ms=5, label="GT  t+7~t+17", zorder=4)
    ax_t.plot(pred_latlon[:, 1], pred_latlon[:, 0], "^--", color="tomato",
              lw=1.5, ms=5, label="Pred t+7~t+17", zorder=4)

    for i, s in enumerate(steps):
        ax_t.annotate(f"t+{s}", xy=(gt_latlon[i, 1], gt_latlon[i, 0]),
                      fontsize=6.5, color="forestgreen",
                      xytext=(3, 3), textcoords="offset points")
        ax_t.annotate(f"t+{s}", xy=(pred_latlon[i, 1], pred_latlon[i, 0]),
                      fontsize=6.5, color="tomato",
                      xytext=(3, -8), textcoords="offset points")

    # 误差数值框
    lines = []
    for i, s in enumerate(steps):
        dlat = pred_latlon[i, 0] - gt_latlon[i, 0]
        dlon = pred_latlon[i, 1] - gt_latlon[i, 1]
        dist = np.sqrt(dlat**2 + dlon**2) * 111.0
        img_rmse_k = np.sqrt(np.mean((pred_imgs[i] - gt_imgs[i])**2)) * BT_STD
        lines.append(
            f"t+{s:2d}: Δlat={dlat:+.2f}°  Δlon={dlon:+.2f}°  ~{dist:4.0f}km  RMSE={img_rmse_k:.1f}K"
        )
    ax_t.text(1.02, 0.98, "\n".join(lines),
              transform=ax_t.transAxes, fontsize=6.8,
              va="top", fontfamily="monospace",
              bbox=dict(boxstyle="round,pad=0.4", fc="lightyellow", alpha=0.9))

    ax_t.set_xlabel("Longitude (°E)", fontsize=9)
    ax_t.set_ylabel("Latitude (°N)",  fontsize=9)
    ax_t.set_title("Track: TF-v2 Autoregressive (t+7 ~ t+17) vs Ground Truth", fontsize=10)
    ax_t.legend(fontsize=8); ax_t.grid(True, lw=0.4, alpha=0.5)

    # 误差折线（内嵌）
    ax_e = ax_t.inset_axes([0.01, 0.01, 0.30, 0.42])
    xs = list(range(T_IN + 1, T_IN + 1 + N_PRED))   # [7..17]
    ax_e.plot(xs, np.abs(pred_latlon[:, 0] - gt_latlon[:, 0]), color="tomato",    lw=1.2, label="|Δlat|")
    ax_e.plot(xs, np.abs(pred_latlon[:, 1] - gt_latlon[:, 1]), color="steelblue", lw=1.2, label="|Δlon|")
    rmse_per_step = [np.sqrt(np.mean((pred_imgs[i] - gt_imgs[i])**2)) * BT_STD for i in range(N_PRED)]
    ax_e2 = ax_e.twinx()
    ax_e2.plot(xs, rmse_per_step, color="purple", lw=1.0, ls=":", label="img RMSE (K)")
    ax_e2.set_ylabel("RMSE (K)", fontsize=5.5); ax_e2.tick_params(labelsize=5)
    ax_e.set_xlabel("Step", fontsize=6); ax_e.set_ylabel("Track err (°)", fontsize=6)
    ax_e.set_title("Per-step error", fontsize=7); ax_e.tick_params(labelsize=5.5)
    lines1, labs1 = ax_e.get_legend_handles_labels()
    lines2, labs2 = ax_e2.get_legend_handles_labels()
    ax_e.legend(lines1 + lines2, labs1 + labs2, fontsize=5.5, loc="upper left")
    ax_e.grid(True, lw=0.3, alpha=0.4)

    fig.subplots_adjust(left=0.04, right=0.88, top=0.97, bottom=0.03)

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
        prog="predict_t7_t17",
        description="TyphoonTransformer_v2 自回归预测 t+7 ~ t+17（固定 11 步）",
    )
    p.add_argument("--benchmark-dir", type=Path,
                   default=PROJECT_ROOT / "data" / "benchmark" / "typhoon_prediction")
    p.add_argument("--ckpt-dir",    type=Path,
                   default=PROJECT_ROOT / "models" / "checkpoints")
    p.add_argument("--typhoon-id",  type=str, default=None,
                   help="台风 ID（默认自动选最长序列）")
    p.add_argument("--start-frame", type=int, default=0,
                   help="在台风序列内从第几帧开始（0 = 序列开头）")
    p.add_argument("--out",         type=Path, default=None,
                   help="输出图像路径（默认 figures/pred_t7_t17_<tid>.png）")
    p.add_argument("--no-show",     action="store_true")
    p.add_argument("--device",      default="auto")
    return p


def resolve_device(arg: str) -> torch.device:
    if arg == "auto":
        if torch.cuda.is_available(): return torch.device("cuda")
        try:
            if torch.backends.mps.is_available(): return torch.device("mps")
        except AttributeError: pass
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
            print(f"Error: typhoon_id '{tid}' not found"); sys.exit(1)
    else:
        tid = meta_full.groupby("typhoon_id").size().idxmax()
        print(f"自动选择最长台风：{tid}")

    grp        = meta_full[meta_full["typhoon_id"] == tid].sort_values("frame_idx")
    frame_idxs = grp["frame_idx"].tolist()[args.start_frame:]
    need = T_IN + N_PRED
    if len(frame_idxs) < need:
        print(f"Error: 偏移后序列仅 {len(frame_idxs)} 帧，需至少 {need} 帧"); sys.exit(1)

    print(f"台风 {tid}: 使用帧 t+1~t+{need}（序列偏移 {args.start_frame}），预测 t+7~t+17")

    zarr_store = load_zarr(zarr_path)
    model      = load_model(args.ckpt_dir, device)

    results = predict(model, zarr_store, meta_df, frame_idxs, device)

    # 打印误差表
    print(f"\n{'Step':>4}  {'GT lat':>8}  {'GT lon':>9}  "
          f"{'Pred lat':>9}  {'Pred lon':>9}  "
          f"{'Δlat':>7}  {'Δlon':>7}  {'dist km':>8}  {'img RMSE K':>10}")
    print("─" * 90)
    for i, s in enumerate(results["steps"]):
        glat, glon = results["gt_latlon"][i]
        plat, plon = results["pred_latlon"][i]
        dlat = plat - glat; dlon = plon - glon
        dist = np.sqrt(dlat**2 + dlon**2) * 111.0
        rmse_k = np.sqrt(np.mean((results["pred_imgs"][i] - results["gt_imgs"][i])**2)) * BT_STD
        print(f" t+{s:<2}  {glat:>8.3f}  {glon:>9.3f}  "
              f"{plat:>9.3f}  {plon:>9.3f}  "
              f"{dlat:>+7.3f}  {dlon:>+7.3f}  {dist:>8.1f}  {rmse_k:>10.2f}")
    print("─" * 90)
    mean_lat = np.abs(results["pred_latlon"][:,0] - results["gt_latlon"][:,0]).mean()
    mean_lon = np.abs(results["pred_latlon"][:,1] - results["gt_latlon"][:,1]).mean()
    mean_rmse = np.sqrt(np.mean((results["pred_imgs"] - results["gt_imgs"])**2)) * BT_STD
    print(f"Mean  |Δlat|={mean_lat:.3f}°  |Δlon|={mean_lon:.3f}°  img RMSE={mean_rmse:.2f} K")

    out_path = args.out or (PROJECT_ROOT / "figures" / f"pred_t7_t17_noise_{tid}_s{args.start_frame}.png")
    visualize(results, tid, frame_idxs, meta_df, out_path, show=not args.no_show)


if __name__ == "__main__":
    main()
