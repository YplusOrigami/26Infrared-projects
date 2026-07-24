# models — 台风预测基线模型

## 目录

- [convlstm\_baseline.py](#convlstm_baselinepy)
  - [模型结构](#模型结构)
  - [数据流](#数据流)
  - [损失函数](#损失函数)
  - [训练](#训练)
  - [推理与评估](#推理与评估)
  - [CLI 参数](#cli-参数)
- [transformer\_baseline.py](#transformer_baselinepy)
  - [架构概述](#架构概述)
  - [与 ConvLSTM 对比](#与-convlstm-对比)
  - [训练](#训练-1)
  - [CLI 参数](#cli-参数-1)
- [输出文件](#输出文件)

---

## convlstm\_baseline.py

读取 `data/benchmark/typhoon_prediction/config.yaml`，对 Digital Typhoon 数据集做**单步台风预测**：

- **输出 A**：下一帧红外亮温图像（256×256）
- **输出 B**：下一时刻的位置增量 Δ(lat, lon)（pressure/wind 隐含在图像里）

---

## 模型结构

```
输入图像序列                    元数据序列
(B, T, 1, 256, 256)           (B, T, 4)
        │                           │
        ▼  对每个时间步独立运行       │ 仅 lat/lon 用于 FiLM
┌───────────────────┐               │
│   空间编码器        │               │
│  Conv(1→16, s=2)  │               │
│  Conv(16→32, s=2) │               │
│  256px → 64px     │               │
└────────┬──────────┘               │
         │ (B, 32, 64, 64)          │
         ▼                          ▼
┌────────────────────┐     ┌─────────────────┐
│  ConvLSTM Cell 1   │◄─── h₁,c₁（循环）      │ FiLM(lat,lon)
│  32 → 64 ch        │     └──── γ₁·h₁ + β₁ ─┘
└────────┬───────────┘
         │ h₁ (B, 64, 64, 64)
         ▼
┌────────────────────┐     ┌─────────────────┐
│  ConvLSTM Cell 2   │◄─── h₂,c₂（循环）      │ FiLM(lat,lon)
│  64 → 64 ch        │     └──── γ₂·h₂ + β₂ ─┘
└────────┬───────────┘
         │ h₂ (B, 64, 64, 64)  ← 仅取最后一步
         │
    ┌────┴──────────────┐
    │                   │
    ▼                   ▼
┌──────────────┐  ┌──────────────────┐
│  图像解码器   │  │  标量头 MLP       │
│  ConvTrans   │  │  GAP(h₂) → (B,64)│
│  64→32→16→1  │  │  Linear(64→64→2) │
│  64→256px    │  └────────┬─────────┘
└──────┬───────┘           │
       │                   ▼
       ▼            Δ(lat, lon)
  Î_{t+1}              (B, 2)
(B, 1, 256, 256)
```

### 各模块说明

| 模块 | 输入 | 输出 | 细节 |
|------|------|------|------|
| 空间编码器 | `(B, 1, 256, 256)` | `(B, 32, 64, 64)` | stride-2 Conv×2，时间步间共享权重 |
| ConvLSTM Cell 1 | `feat + h₁` | `h₁ (B, 64, 64, 64)` | 单个 Conv2d 计算四门 i/f/g/o |
| MetaFiLM 1 | `(B, 2)` lat/lon | `γ₁, β₁ (B, 64, 1, 1)` | SiLU MLP，残差初始化 γ≈1, β≈0 |
| ConvLSTM Cell 2 | `h₁ + h₂` | `h₂ (B, 64, 64, 64)` | 同上 |
| MetaFiLM 2 | `(B, 2)` lat/lon | `γ₂, β₂ (B, 64, 1, 1)` | 同上 |
| 图像解码器 | `h₂` | `(B, 1, 256, 256)` | ConvTranspose×2 上采样 |
| 标量头 MLP | `GAP(h₂)` | `(B, 2)` Δ(lat, lon) | 不再需要 meta concat |

**参数量**：583,875（约 0.58M）

---

## 数据流

```
data/benchmark/typhoon_prediction/
    config.yaml          ← 读取 T_in=6, processed_dir 等参数
    train.parquet        ← frame_idx + lat/lon/pressure/wind/grade

data/processed/digital_typhoon/
    images.zarr          ← (N, 1, 256, 256) float32 亮温 K
    metadata.parquet

                  滑动窗口构建（步长=1）
                  ┌──────────────────────────────────────────────┐
台风序列帧: │ 1 │ 2 │ 3 │ 4 │ 5 │ 6 │ 7 │ 8 │ 9 │ ...  │
                  └──────────────────────────────────────────────┘
窗口 0:     [1  2  3  4  5  6] → 目标 7
窗口 1:       [2  3  4  5  6  7] → 目标 8
窗口 2:         [3  4  5  6  7  8] → 目标 9
...

数据集划分：按台风 ID 随机 85% train / 15% val
（当 benchmark val/test 为空时自动退回此方案）
```

### 归一化

| 变量 | 均值 | 标准差 | 备注 |
|------|------|--------|------|
| 亮温 BT | 250 K | 30 K | 图像归一化 |
| lat | 20° | 10° | |
| lon | 140° | 20° | |
| pressure | 990 hPa | 15 hPa | |
| wind | 30 kt | 20 kt | |
| Δ(标量) | 0 | 同上 `std` | delta 用相同 std 归一化 |

---

## 损失函数

$$\mathcal{L} = \underbrace{\text{MSE}(\hat{I}_{t+1},\, I_{t+1})}_{\mathcal{L}_\text{img}} + \lambda \cdot \underbrace{\text{MSE}(\hat{\Delta},\, \Delta)}_{\mathcal{L}_\text{meta}}$$

- $\hat{\Delta} = \Delta(\text{lat}, \text{lon})$（2 维）；pressure/wind 隐含在图像里不再显式预测
- $\lambda = 10$（默认），补偿图像与标量量级差异
- 梯度裁剪：norm ≤ 1.0，防止 ConvLSTM 梯度爆炸
- 优化器：Adam，lr=1e-3，CosineAnnealingLR 调度

---

## 超参改动记录

### 2026-07-17 — 爆炸 loss 修复

**问题**：训练日志中 `train_loss ≈ 255,460`，而 `val_loss ≈ 0.08`，两者相差近 6 个数量级。

**根因**：梯度爆炸（gradient explosion）。每个 epoch 约有 2 个 batch 触发 loss 爆炸到 ~2.19 亿（`l_meta` 方向暴涨），这 2 个 batch 的贡献主导了全局 `img_tot`，最终 `img_tot / N ≈ 255,460`。`clip_grad_norm(1.0)` 只限制梯度范数，不能阻止已经损坏的权重在下次前向传播中产生极大输出。

**验证**：爆炸仅发生在 `training=True` 的 epoch（有权重更新），`val` 以 `no_grad` 运行故不受影响。`4,869,633 × 128 + 218,783,504 × 128 + 874 × 0.2 × 128 ≈ 28,627,623,910`，除以 `N=112,063` 精确等于 `255,460`。

**修复（已写入代码）**：

```python
# run_epoch 中，backward 之后、step 之前
if not (torch.isfinite(loss) and loss.item() < 1e6):
    optimiser.zero_grad()   # 丢弃本次爆炸梯度，跳过权重更新
else:
    optimiser.step()

# 累计统计时也过滤爆炸 batch，让 train_loss 回归真实量级
if torch.isfinite(loss):
    tot      += loss.item() * B
    img_tot  += l_img.item() * B
    meta_tot += l_meta.item() * B
```

**推荐超参调整**（从根源减少爆炸触发频率）：

| 参数 | 旧值（run_all.sh） | 推荐值 | 说明 |
|------|-------------------|--------|------|
| `--lr` (ConvLSTM) | `3e-3` | `5e-4` | 线性缩放后仍偏高，降低可减少权重跳动 |
| `--lr` (Transformer) | `3e-3` | `5e-4` | 同上；warmup 阶段尤其敏感 |
| `--lam` | `10` | `1` | λ=10 放大了 `l_meta` 梯度，是爆炸的直接诱因；降至 1 后两个 loss 量级更均衡 |
| `clip_grad_norm` | `1.0` | `0.5` | 更严格的梯度裁剪作为第二道防线 |

---

### 2026-07-17 — 统计累积 bug 修复

**问题**：修复爆炸保护后 `train_loss` 仍高达 30 万量级（比之前更糟）。

**根因**：step 跳过和统计累积用了不同的条件：

```python
# step 跳过：正确，用双重条件
if not (torch.isfinite(loss) and loss.item() < 1e6):
    optimiser.zero_grad()

# 统计累积：只检查 isfinite，漏掉 < 1e6 ← bug
if torch.isfinite(loss):
    tot += loss.item() * B
```

爆炸 batch（loss 高达 1.17B、723M 等）是有限浮点数，通过了 `isfinite` 检查，直接进入统计，把均值拉到几十万。

**修复**：累积条件改为与 step 跳过一致的双重条件 `isfinite AND < 1e6`。

---

### 2026-07-18 — v1 模型：exposure bias 修复

**问题**：自回归推理时图像越来越糊、轨迹方向错乱。

**根因**：Exposure Bias（训练/推理分布不匹配）。

- 训练全程用真实帧（teacher forcing），模型从未见过自己的输出作为输入
- 推理时预测帧逐步替换真实帧，误差指数级积累
- 轨迹额外有累积误差：预测 Δ(lat,lon) 需要逐步叠加，每步的参考点都是上一步的预测值，方向误差会快速发散

**修复（写入 _v1 文件）**：

**1. Scheduled Sampling**（`convlstm_baseline_v1.py` / `transformer_baseline_v1.py`）

训练时以概率 `ss_prob` 把输入窗口中的帧替换为模型自己的预测值，`ss_prob` 从 0 线性升到 `--ss-max`（默认 0.5）。让模型在训练期间就接触自己产生的分布。

```python
# 训练时对每帧随机替换（无梯度，TBPTT-0 近似）
for t in range(1, T):
    if torch.rand(B) < ss_prob:
        pred_t, _ = model(prefix_so_far, ...)
        imgs_ss[:, t] = pred_t
```

**2. 绝对坐标预测**（取代 Δ 输出）

标量头改为直接预测下一帧的归一化绝对 (lat, lon)，推理时不再做累加，消除位置误差的逐步积累。

| | v0 | v1 |
|--|----|----|
| 训练标签 | 归一化 Δ(lat, lon) | 归一化绝对 (lat, lon) |
| 推理 | `cur += Δ`（误差累积） | 直接读取预测值 |

**ConvLSTM_v1 额外改动**：forget gate 偏置初始化为 1，减少早期梯度爆炸频率。

**新文件**：`convlstm_baseline_v1.py`、`transformer_baseline_v1.py`  
**新 checkpoint**：`convlstm_v1_best.pt`、`transformer_v1_best.pt`（不覆盖 v0）

---

### 2026-07-21 — v3 模型：频谱 + 梯度损失（anti-blur）

详见 [CHANGELOG.md](CHANGELOG.md#v3-2026-07-21--频谱--梯度损失anti-blur)。

**新文件**：`transformer_baseline_v3.py`  
**新 checkpoint**：`transformer_v3_best.pt`  
**架构**：与 v2 完全相同（458,867 参数）  
**训练**：
```bash
bash train_v1.sh transformer_v3
# 或自定义权重
LAM_GRAD=2.0 LAM_FFT=0.2 bash train_v1.sh transformer_v3
```

**问题**：v1 的 4 个 Local(2,8,8) block 全部用相同切法，cuboid 边界处的 token 永远无法相互 attend，中程时序趋势（全 T=6 内）也没有直接路径。

**改动**：固定 6-block pattern，每对覆盖一类依赖：

| Block | 类型 | 窗口 | Shift | 覆盖范围 |
|-------|------|------|-------|----------|
| 0 | Local | (2,8,8) | — | 短程时空（2h×64px） |
| 1 | Local | (2,8,8) | (1,4,4) | Block-0 所有边界 |
| 2 | Axial-T | (6,1,1) | — | 完整 T=6 时序，逐像素 |
| 3 | Axial-S | (1,8,8) | — | 单帧内空间窗口 |
| 4 | Large | (3,16,16) | — | 中程（3h×128px） |
| 5 | Large | (3,16,16) | (1,8,8) | Block-4 所有边界 |

**Shift 实现**：Cyclic roll + 预计算 attention mask（与 Swin Transformer 相同思路，扩展到 3-D 时空）。mask 在 `__init__` 中 `register_buffer`，推理期间无额外计算开销。mask 值：同窗口 token 对为 0，跨边界 token 对为 −100（等效 −∞，softmax 后为 0）。

**参数量**：`dim=64, n_heads=4` 下约 **0.47M**（v1 约 0.31M）。Axial-T 的 tokens/cuboid=6 极省，额外开销主要来自 Large block。

**固化架构**：v2 不暴露 `--n-blocks/--t-win/--win-size` 参数，block pattern 写死在 `_BLOCK_PATTERNS`。

**新文件**：`transformer_baseline_v2.py`  
**新 checkpoint**：`transformer_v2_best.pt`

```bash
# 训练
python models/transformer_baseline_v2.py --epochs 50 --ss-max 0.5

# 仅训练 v2（用 train_v1.sh）
bash train_v1.sh transformer_v2
```


# 自定义
python models/convlstm_baseline.py \
    --epochs 50 \
    --batch-size 8 \
    --lr 3e-4 \
    --lam 10 \
    --device cuda          # 或 mps / cpu

# 指定 benchmark 目录（非默认路径时）
python models/convlstm_baseline.py \
    --benchmark-dir data/benchmark/typhoon_prediction

# 后台训练并记录日志
nohup python models/convlstm_baseline.py > /tmp/train.log 2>&1 &
tail -f /tmp/train.log
```

训练过程输出：

```
Epoch  train_loss  train_img  train_meta   val_loss   val_img   val_meta
────────────────────────────────────────────────────────────────────────
    1      0.1839      0.0810      0.0103     0.1611    0.0760    0.0085 ✓
    2      ...
```

`✓` 表示 val loss 创新低，自动保存 checkpoint。

---

## 推理与评估

```bash
# 加载最优 checkpoint，打印验证集前 5 个样本的标量误差
python models/convlstm_baseline.py --eval-only
```

输出示例：

```
──────────────────────────────────────────────────────────────────────
Sample    Δlat err    Δlon err      ΔP err   Δwind err
──────────────────────────────────────────────────────────────────────
     0       0.23°       0.31°    1.2 hPa      3.4 kt
     1       0.18°       0.25°    0.9 hPa      2.8 kt
──────────────────────────────────────────────────────────────────────
```

误差单位已还原为物理量（度 / hPa / kt）。

---

## CLI 参数

| 参数 | 默认 | 说明 |
|------|------|------|
| `--benchmark-dir` | `data/benchmark/typhoon_prediction` | benchmark 目录，读取 config.yaml |
| `--epochs` | 30 | 训练轮数 |
| `--batch-size` | 4 | 批大小 |
| `--lr` | 1e-3 | 初始学习率 |
| `--lam` | 10.0 | 标量损失权重 λ |
| `--ckpt-dir` | `models/checkpoints` | checkpoint 保存目录 |
| `--eval-only` | — | 只跑评估，不训练 |
| `--device` | `auto` | `auto` / `cpu` / `cuda` / `mps` |

---

---

## transformer\_baseline.py

参照 **Earthformer**（Gao et al., NeurIPS 2022）和 **EF Sat2Rad**（Liu et al., AMS AIES 2024）的思路，用 **Cuboid 三维局部窗口注意力**替换 ConvLSTM 的循环结构。所有帧并行处理，时空联合建模，更适合 GPU 批量训练。

### 架构概述

```
输入图像序列                      元数据序列
(B, T, 1, 256, 256)              (B, T, 4)
        │                              │
        ▼  per-frame CNN 编码器（共享权重）│
┌────────────────────┐                 │
│  Conv(1→32, s=2)   │ 256→128 px      │
│  Conv(32→64, s=2)  │ 128→64 px       │
└────────┬───────────┘                 │
         │ (B, T, 64, 64, 64)          │
         ▼                             │
┌──────────────────────────────┐       │
│  CuboidST Block × 4          │       │
│  ┌────────────────────────┐  │       │
│  │ Cuboid 3D 窗口注意力    │  │       │
│  │ (t_win=2, h=8, w=8)    │  │       │
│  │ 128 tokens / 窗口       │  │       │
│  │ 时空联合 MHA            │  │       │
│  └────────────────────────┘  │       │
│  + LayerNorm + FFN            │       │
└────────────┬─────────────────┘       │
             │ 取最后时间步 (B, 64, 64, 64)
        ┌────┴──────────────────┐      │
        │                       │      │
        ▼                       ▼      │
┌──────────────┐   ┌────────────────────────────────┐
│  图像解码器   │   │  标量头 MLP                     │
│  ConvTrans×2 │   │  GAP(last) → (B, 64)           │
│  64→32→16→1  │   │  concat last_meta → (B, 68)    │
│  64→256 px   │   │  Linear(68→128→64→4)            │
└──────┬───────┘   └──────────────┬─────────────────┘
       │                          │
       ▼                          ▼
  Î_{t+1}                 Δ(lat, lon, P, wind)
(B, 1, 256, 256)                (B, 4)
```

**Cuboid 注意力原理：**

将 `(T, H, W)` 时空体切成不重叠的三维 cuboid `(t_win × h_win × w_win)`，在每个 cuboid 内做完整 Multi-head Self-Attention。默认 `(2, 8, 8)` = 128 tokens/窗口。

与之前的分解式方案的关键差异：

| | 分解式（旧） | Cuboid（新） |
|-|------------|------------|
| 耦合方式 | 空间 → 时间两步串联，各自独立 | 时空在同一 attention 中联合建模 |
| 跨帧位置交互 | 位置 (t=0, h=3) 无法直接 attend (t=1, h=4) | 同一 cuboid 内可直接交互，捕捉台风眼移动 |
| 计算量 | O(T·H·W·win² + T²·H·W) | O(T·H·W·(t_win·h_win·w_win)²) — 同量级 |

### 各模块说明

| 模块 | 输入 | 输出 | 参数量 |
|------|------|------|--------|
| CNN 编码器（共享） | `(B·T, 1, 256, 256)` | `(B·T, 64, 64, 64)` | ~18K |
| CuboidAttention（每块） | `(B, T, 64, 64, 64)` | 同形状 | ~66K |
| 图像解码器 | `(B, 64, 64, 64)` | `(B, 1, 256, 256)` | ~43K |
| 标量头 MLP | `(B, 64)` | `(B, 2)` Δ(lat,lon) | ~4K |

**参数量**：~287,285（约 0.29M）

| 维度 | ConvLSTM | Transformer |
|------|----------|-------------|
| 时序建模 | 循环（串行，T 步顺序执行） | 注意力（并行，全帧同时处理） |
| 时空耦合 | 空间卷积 + 时序循环（解耦） | Cuboid 联合注意力（耦合） |
| 地理条件化 | FiLM(lat,lon)，每个 LSTM 步调制 | FiLM(lat,lon)，每个 Block 调制 |
| 标量预测 | GAP → MLP → Δ(lat,lon) | GAP → MLP → Δ(lat,lon) |
| 空间感受野 | 逐层扩展（卷积核 3×3） | 局部 cuboid（2×8×8） |
| 参数量 | 0.58M | 0.31M（默认 dim=64） |
| 优化器 | Adam + CosineAnnealing | AdamW + Warmup-Cosine |
| 损失函数 | 相同：MSE(img) + λ·MSE(Δlat,Δlon) | 相同 |
| checkpoint | `convlstm_best.pt` | `transformer_best.pt` |

### 训练

```bash
# 默认配置（dim=64, 4 blocks, 4 heads, t_win=2, win=8）
python models/transformer_baseline.py

# GPU 大配置（建议 cuda 上使用）
python models/transformer_baseline.py \
    --dim 128 --n-blocks 6 --n-heads 8 --t-win 3 --win-size 8 \
    --epochs 50 --batch-size 16 --lr 3e-4 --device cuda

# 仅评估
python models/transformer_baseline.py --eval-only

# 后台
nohup python models/transformer_baseline.py > /tmp/train_tf.log 2>&1 &
tail -f /tmp/train_tf.log
```

训练额外输出当前学习率（支持 warmup）：

```
Epoch  train_loss  train_img  train_meta   val_loss   val_img   val_meta        lr
────────────────────────────────────────────────────────────────────────────────────
    1      0.2103      0.0921      0.0118     0.1834    0.0812    0.0102  5.00e-05 ✓
    2      ...
```

### CLI 参数

| 参数 | 默认 | 说明 |
|------|------|------|
| `--benchmark-dir` | `data/benchmark/typhoon_prediction` | benchmark 目录 |
| `--epochs` | 30 | 训练轮数 |
| `--batch-size` | 4 | 批大小 |
| `--lr` | 5e-4 | 初始学习率 |
| `--lam` | 10.0 | 标量损失权重 λ |
| `--dim` | 64 | 特征通道宽度 |
| `--n-blocks` | 4 | CuboidST Block 数量 |
| `--n-heads` | 4 | 注意力头数 |
| `--t-win` | 2 | 时间维度窗口大小 |
| `--win-size` | 8 | 空间窗口大小（`h_win = w_win`） |
| `--ckpt-dir` | `models/checkpoints` | checkpoint 保存目录 |
| `--eval-only` | — | 只跑评估 |
| `--device` | `auto` | `auto` / `cpu` / `cuda` / `mps` |

---

## 输出文件

```
models/
    checkpoints/
        convlstm_best.pt      ← ConvLSTM val loss 最优权重
        transformer_best.pt   ← Transformer val loss 最优权重
    inference_demo.py         ← 自回归多步推理 & 可视化脚本
    README.md                 ← 本文件
figures/
    inference_convlstm_<tid>_s<start>.png   ← 推理结果图（自动生成）
```

---

## inference_demo.py — 自回归多步推理与可视化

选取一段台风序列，以前 6 帧为输入，滚动预测后续所有帧，并将预测结果与真实数据逐步可视化对比。

### 工作流程

```
输入帧 [1, 2, 3, 4, 5, 6]
        │
        ▼  模型前向
   预测 t+7（图像 + Δlat/Δlon）
        │
        ▼  滑动窗口：丢弃帧 1，追加预测帧 7
输入帧 [2, 3, 4, 5, 6, 7_pred]
        │
        ▼  ...
   预测 t+8, t+9, ...（误差逐步累积）
```

### 输出内容

1. **逐步误差表**（终端打印）：每一步真实轨迹 / 预测轨迹 / 经纬度误差 / km 距离
2. **汇总指标**：平均 |Δlat|、|Δlon|，图像 RMSE（K）
3. **可视化图**（PNG）：
   - 第 1–2 行：均匀抽取 ≤8 步的预测 / 真实亮温图像（还原到 K）
   - 第 3 行：差异图 `|Pred − GT|`（K）
   - 第 4 行：台风轨迹对比（真实 vs 预测），含逐步误差注记和误差曲线小图

### 用法

```bash
# ConvLSTM，自动选最长台风，预测 24 步，结果存 figures/
python models/inference_demo.py

# 指定 Transformer
python models/inference_demo.py --model transformer

# 指定台风 + 步数 + 输出路径
python models/inference_demo.py \
    --typhoon-id 201109 \
    --max-steps 18 \
    --out figures/demo_tf.png

# 无显示环境（服务器）
python models/inference_demo.py --no-show --out figures/demo.png

# 从序列中间开始（跳过前 100 帧）
python models/inference_demo.py --start-frame 100 --max-steps 12
```

### CLI 参数

| 参数 | 默认 | 说明 |
|------|------|------|
| `--model` | `convlstm` | `convlstm` 或 `transformer` |
| `--benchmark-dir` | `data/benchmark/typhoon_prediction` | benchmark 目录 |
| `--ckpt-dir` | `models/checkpoints` | checkpoint 目录 |
| `--typhoon-id` | 自动（最长序列） | 指定台风 ID |
| `--start-frame` | `0` | 在台风序列内的起始偏移 |
| `--max-steps` | `24` | 最多预测步数 |
| `--out` | 自动生成路径 | 输出图像路径（`None` 则不保存） |
| `--no-show` | — | 不弹窗（服务器环境） |
| `--device` | `auto` | `auto` / `cpu` / `cuda` / `mps` |
