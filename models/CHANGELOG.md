# models/CHANGELOG.md

每次模型迭代在此记录：问题诊断、根因分析、修改内容。

---

## [v3] 2026-07-21 — 频谱 + 梯度损失（anti-blur）

### 问题诊断：v2 自回归预测图像持续糊化

**现象**：t+7 以后预测图像越来越平滑，纹理逐渐消失，视觉上与输入差异极小，不像真实台风图像。

**是否 collapse？** 否。以下证据排除了 collapse：

| 指标 | 数值 | 说明 |
|------|------|------|
| 模型 MSE（50 样本均值） | 0.100 | |
| 持续性基线 MSE（复制最后一帧） | 0.230 | 模型比持续性好 **2.3×** |
| 全局均值图 MSE（完全 collapse 的目标） | 0.647 | 模型比均值图好 **6.4×** |
| 正常输入 vs 零输入的输出 MAE | 0.766 | 输出对输入高度敏感，不同输入产生完全不同输出 |
| 10 个不同台风预测间相关性均值 | 0.231 | GT 自然相关性均值 0.208，模型无模态坍缩 |

**真正根因：MSE regression-to-mean + 自回归 std 衰减**

MSE 损失的最优解在数学上是条件均值，输出天然比 GT 更平滑：
- 单步预测：pred_std ≈ 0.895 vs GT_std ≈ 0.942（降低 5%）
- 这 5% 的 std 缺失在自回归时指数级放大：

```
步数      pred_std   窗口内各帧 std
t+7       0.895      [0.947 0.945 0.947 0.949 0.948 0.942]   ← 全为GT帧
t+9       0.817      [0.947 0.949 0.948 0.942 0.895 0.856]   ← 开始引入预测帧
t+12      0.696      [0.942 0.895 0.856 0.817 0.779 0.737]   ← 窗口全为模糊帧
t+18      0.640      [全为模糊帧]                              ← std 降低 32%
```

**推理 trick（方案三）的局限性**：在预测帧滚入窗口前注入高斯噪声可以延缓 std 衰减，改善经度漂移（1.077°→0.341°），但不能从根本上修复，因为模型网络权重本身仍在学习输出模糊中值。图像形态上仍无法复现真实台风的边缘和纹理。

**训练日志中的 epoch 23/24 spike**：train_loss 从 ~0.09 跳至 3.72 / 4.23，为梯度爆炸事件，被 `clip_grad_norm(1.0)` + skip 救回，val_loss 未受影响，checkpoint 完好。

### 修改内容（v3）

**新增两个损失项**，直接对抗 MSE 导致的高频抑制：

#### 1. 空间梯度损失（`gradient_loss`）

```python
l_grad = MSE(∂x pred, ∂x gt) + MSE(∂y pred, ∂y gt)
```

用一阶有限差分计算 x/y 方向梯度，惩罚边缘和纹理的缺失。量级：约 0.002–0.010（归一化空间）。

#### 2. FFT 幅度谱损失（`fft_magnitude_loss`）

```python
l_fft = MSE(|rfft2(pred, norm="ortho")|, |rfft2(gt, norm="ortho")|)
```

用正交归一化的 2D 实 FFT 比较幅度谱，直接惩罚高频功率的缺失。`ortho` 归一化使量级与像素空间 MSE 可比。

#### 总损失

```
L = MSE(pred, gt)              # l_img
  + λ      · MSE(latlon)       # l_meta
  + λ_grad · l_grad            # 梯度 loss（默认 1.0）
  + λ_fft  · l_fft             # FFT loss（默认 0.1）
```

#### 新 CLI 参数

| 参数 | 默认 | 说明 |
|------|------|------|
| `--lam-grad` | `1.0` | 梯度损失权重 |
| `--lam-fft`  | `0.1` | FFT 幅度谱损失权重 |

#### 文件与 checkpoint

- 新文件：`models/transformer_baseline_v3.py`
- Checkpoint：`models/checkpoints/transformer_v3_best.pt`（不覆盖 v2）
- 架构与 v2 完全相同（458,867 参数），仅损失函数改变

---

## [v2] 2026-07-18 — shift + axial 6-block Cuboid Transformer

### 问题诊断：v1 的 block boundary 覆盖缺失

**现象**：v1 用 4 个完全相同的 Local(2,8,8) block，所有 block 用同一种窗口切法，cuboid 边界处的 token 永远无法在任何 block 内互相 attend；同时缺少覆盖完整 T=6 时序的路径。

**根因**：单一窗口划分策略的结构性限制：
- 边界 token 只能和自己同窗口的 token 交互，跨 cuboid 边界的依赖被永久截断
- 没有任何 block 能在一次 attention 中看到全部 6 帧，中程时序趋势无直接路径

### 修改内容（v2）

固定 6-block pattern，每对覆盖一类依赖：

| Block | 类型 | 窗口 | Shift | 覆盖范围 |
|-------|------|------|-------|----------|
| 0 | Local | (2,8,8) | — | 短程时空 |
| 1 | Local | (2,8,8) | (1,4,4) | Block-0 所有边界 |
| 2 | Axial-T | (6,1,1) | — | 完整 T=6 时序，逐像素 |
| 3 | Axial-S | (1,8,8) | — | 单帧内空间窗口 |
| 4 | Large | (3,16,16) | — | 中程（3h×128px） |
| 5 | Large | (3,16,16) | (1,8,8) | Block-4 所有边界 |

Shift 用 cyclic roll + 预计算 attention mask 实现（Swin-3D 风格），mask 在 `__init__` 中 `register_buffer`，无推理开销。

- 新文件：`models/transformer_baseline_v2.py`
- Checkpoint：`models/checkpoints/transformer_v2_best.pt`
- 参数量：458,867（v1 约 310K）

**v2 训练结果**：best val_img = 0.0750（36 个 epoch 时终止，ETA 约 25h）

---

## [v1] 2026-07-18 — Exposure Bias 修复 + 绝对坐标预测

### 问题诊断：v0 自回归推理发散

**现象**：推理时图像越来越糊，轨迹方向快速偏离真实路径。

**根因**：
1. **Exposure Bias**：训练全程用真实帧（teacher forcing），从未见过自己的预测输出作为输入，推理时分布偏移指数累积
2. **坐标累积误差**：预测 Δ(lat,lon) 逐步叠加，每步参考点都是上一步的预测值，方向误差无法收敛

**修改**：
1. **Scheduled Sampling**：训练时以概率 `ss_prob`（0→`ss_max`）将输入帧替换为模型预测值
2. **绝对坐标预测**：scalar head 改为直接预测归一化绝对 (lat, lon)，推理时不再累加 delta

- 新文件：`convlstm_baseline_v1.py`、`transformer_baseline_v1.py`

---

## [v0] 2026-07-17 — 梯度爆炸修复 + 统计 bug 修复

### 问题 1：梯度爆炸导致 train_loss 虚高

**根因**：每个 epoch 约有 2 个 batch 触发梯度爆炸，loss 达 ~2 亿，`clip_grad_norm` 不能阻止已损坏权重的后续异常输出，爆炸 batch 直接进入统计均值导致 train_loss ≈ 255,460。

**修复**：backward 后检测 `isfinite(loss) AND loss < 1e6`，爆炸时跳过 `optimizer.step()`。

### 问题 2：统计累积条件与 skip 条件不一致

**根因**：skip 用双重条件，累积只用 `isfinite`，有限但极大的 loss 值（~1B）通过过滤进入均值统计。

**修复**：累积条件改为与 skip 一致的双重条件。
