# NeST 方法逐步伪代码详解

> 对应论文：arXiv:2605.16447v2（ICML 2026）
> 本文档按"数据流"顺序还原 NeST 的每一步操作，所有符号与原文保持一致。

---

## 符号表

| 符号 | 含义 |
|------|------|
| $N$ | 节点数（传感器数量） |
| $M$ | 区域数，$M \approx 0.2N$，$M \ll N$ |
| $L$ | 历史输入长度（上下文窗口） |
| $P$ | 单步预测的 patch 长度 |
| $H$ | 总预测步长，$H = k \cdot P$（$k$ 次自回归） |
| $C$ | 每个节点的特征维度 |
| $d$ | 模型隐层维度 |
| $Q$ | 分位数回归的分位数个数 |
| $\mathbf{X}_t \in \mathbb{R}^{N \times C}$ | $t$ 时刻所有节点的观测值 |
| $\mathbf{Z}_{t,m} \in \mathbb{R}^{C}$ | $t$ 时刻第 $m$ 个区域的质心特征 |
| $\mathbf{S} \in \{0,1\}^{N \times M}$ | 节点→区域分配矩阵 |

---

## 阶段一：离线预处理——谱聚类构建区域分配矩阵

**只在训练前运行一次，是纯数据处理步骤，不涉及梯度。**

```python
def spectral_clustering_preprocess(X_train, M, sigma, n_init=10, kmeans_iters=300):
    """
    X_train: shape (T_train, N, C) — 完整训练序列
    M: 目标区域数
    sigma: 高斯核带宽
    返回: S (N, M) 分配矩阵，C_proto (M, T_train) 区域原型序列
    """

    # ── Step 1：计算时序亲和矩阵 ──────────────────────────────────────
    # 把训练序列划分为 T̃=100 个不重叠的 chunk（与数据内在周期对齐）
    T_tilde = 100
    chunk_size = T_train // T_tilde

    # 每个节点在每个 chunk 内取均值 → 得到 (N, T̃) 的粗粒度表示
    X_chunked = X_train.reshape(T_tilde, chunk_size, N, C).mean(axis=1)  # (T̃, N, C)
    X_chunked = X_chunked.transpose(1, 0, 2)                              # (N, T̃, C)

    # 计算节点对之间的平均 L2 距离
    # d_ij = (1 / (2σ²T̃)) * Σ_k ||X_i^(k) - X_j^(k)||²
    diff = X_chunked[:, None, :, :] - X_chunked[None, :, :, :]           # (N, N, T̃, C)
    dist_sq = (diff ** 2).sum(axis=(-1, -2)) / (2 * sigma**2 * T_tilde)  # (N, N)

    # 高斯核相似度矩阵（对角线置0，避免自环）
    W = exp(-dist_sq)
    fill_diagonal(W, 0)

    # ── Step 2：归一化图拉普拉斯 ─────────────────────────────────────
    D = diag(W.sum(axis=1))                        # 度矩阵
    D_inv_sqrt = diag(1 / sqrt(diag(D)))
    L_sym = I - D_inv_sqrt @ W @ D_inv_sqrt        # 归一化拉普拉斯

    # ── Step 3：谱嵌入 + K-means ──────────────────────────────────────
    # 取最小的 M 个特征向量（对应最小特征值，即最平滑的基底）
    eigenvalues, U_M = eigh(L_sym, subset_by_index=[0, M-1])  # U_M: (N, M)

    # 对每行做 L2 归一化（标准谱聚类做法）
    U = U_M / norm(U_M, axis=1, keepdims=True)   # (N, M)

    # K-means 聚类，得到分配矩阵 S
    labels = kmeans(U, k=M, n_init=n_init, max_iter=kmeans_iters)
    S = one_hot(labels, num_classes=M)             # (N, M)，S[i,m]=1 表示节点i属于区域m

    # ── Step 4：计算区域质心序列（用于训练时的 teacher forcing） ──────
    # Z_t,m = Σ_i S[i,m] * X[t,i] / Σ_i S[i,m]
    # 等价于按区域做平均池化
    cluster_sizes = S.sum(axis=0)                  # (M,)
    C_proto = (S.T @ X_train.reshape(T_train, N)) / cluster_sizes[:, None]  # (M, T_train)

    return S, C_proto
```

**这一步完成后，每个训练样本 $(t)$ 对应的未来质心 $\mathbf{Z}_{t+1:t+P}$ 可以直接从 `C_proto` 切片得到。**

---

## 阶段二：前向传播（单步 patch 预测）

整个模型做一件事：**给定过去 $L$ 帧节点序列和未来 $P$ 帧区域质心（宏观引导），预测未来 $P$ 帧节点状态和再之后 $P$ 帧的区域质心。**

```python
def forward(X_past, Z_future_gt_or_pred, model_params):
    """
    X_past:            (N, L, C)  — 过去 L 步的节点级观测
    Z_future_gt_or_pred: (M, P, C) — 未来 P 步的区域质心（训练时=真值，推断时=边界解码器输出）
    返回:
        X_hat_next:    (N, P, C)  — 预测的下一个 patch 节点级状态
        Z_hat_next2:   (M, P, Q)  — 预测的再下一个 patch 区域质心（多分位数）
    """

    # ── Step 1：双时域编码（Dual-Horizon Encoding）────────────────────
    # 把历史节点序列压平后投影到 d 维
    # Flatten: (N, L, C) → (N, L*C)，然后 Linear → (N, d)
    H_x_past = Linear_x(X_past.flatten(dims=[L, C]))    # (N, d)
    H_x_past = H_x_past + TE_x + SE_node               # 加时间嵌入 + 空间嵌入

    # 把未来区域质心序列压平后投影到 d 维
    # Flatten: (M, P, C) → (M, P*C)，然后 Linear → (M, d)
    H_z_fut  = Linear_z(Z_future_gt_or_pred.flatten(dims=[P, C]))  # (M, d)
    H_z_fut  = H_z_fut + TE_z + SE_region              # 加时间嵌入 + 区域嵌入

    # ── Step 2：跨尺度双向交叉注意力（Cross-Scale Interaction）────────
    # 经过 l 层，每层结构相同：

    for layer in range(num_cross_attn_layers):          # 论文中 l=4~6 层

        # 自顶向下（Top-Down Guidance）：
        # 节点 token 以区域 token 为 K、V，"查询"未来宏观趋势
        # Q=H_x_past, K=H_z_fut, V=H_z_fut
        H_x_past = Attention(Q=H_x_past, K=H_z_fut, V=H_z_fut)   # (N, d)

        # 自底向上（Bottom-Up Refinement）：
        # 区域 token 以更新后的节点 token 为 K、V，"吸收"最新局部细节
        # Q=H_z_fut, K=H_x_past_updated, V=H_x_past_updated
        H_z_fut  = Attention(Q=H_z_fut, K=H_x_past, V=H_x_past)  # (M, d)

    # 注意：复杂度为 O(l·N·M·d)，因 M≪N，远低于全节点自注意力 O(l·N²·d)

    # ── Step 3：双头解码（Dual-Head Decoding）─────────────────────────
    # 节点头：预测下一个 patch 的逐节点状态
    X_hat_next  = Proj_x(H_x_past)                    # (N, d) → (N, P, C)

    # 区域头：预测再下一个 patch 的宏观状态（多分位数）
    # 输出 Q 个分位数：τ₁, τ₂, ..., τ_Q（如 {0.1, 0.5, 0.9}）
    Z_hat_next2 = Proj_z(H_z_fut)                     # (M, d) → (M, P, Q)

    return X_hat_next, Z_hat_next2
```

---

## 阶段三：边界解码（Boundary Decoder）

**解决的问题：推断时没有真实的未来质心 $\mathbf{Z}_{t+1:t+P}$，需要从历史信息中估算。**

```python
def boundary_decode(H_x_past_updated, model_params):
    """
    在已经做完 Step 2 的交叉注意力之后，
    用一个专用解码器从节点信息中重建"本步"的未来质心。

    H_x_past_updated: (N, d) — 经过交叉注意力更新后的节点 token
    H_zeros_z:        (M, d) — 全零初始化的区域 token（表示"未知"）
    """

    # 用全零区域 token 作为 Query，以节点 token 为 K、V
    # 含义：从节点历史中"读出"宏观趋势的估计
    H_zeros_z = zeros(M, d)
    Z_hat_boundary = Attention(Q=H_zeros_z, K=H_x_past_updated, V=H_x_past_updated)
    Z_hat_boundary = Proj_bd(Z_hat_boundary)           # (M, d) → (M, P, Q)

    # 取中位数分位数（τ=0.5）作为确定性引导
    Z_hat_boundary_median = Z_hat_boundary[:, :, quantile_index_0_5]  # (M, P, C)

    return Z_hat_boundary_median
```

---

## 阶段四：训练流程（含 Scheduled Sampling）

```python
def train(dataset, model, max_epochs, gamma, min_prob_r):
    """
    dataset 中每条样本为一个四元组：
        u_t     = X_{t-L+1:t}       (N, L, C)  — 历史节点序列（"微观"过去）
        z_{t+1} = Z_{t+1:t+P}       (M, P, C)  — 当前 patch 真实区域质心（"宏观"现在+近未来）
        u_{t+1} = X_{t+1:t+P}       (N, P, C)  — 当前 patch 真实节点状态（预测目标）
        z_{t+2} = Z_{t+P+1:t+2P}    (M, P, C)  — 下一 patch 真实区域质心（辅助监督目标）
    """

    p_tf = 1.0  # teacher forcing 概率，初始为1（完全使用真值引导）

    for epoch in range(1, max_epochs + 1):

        # ── Scheduled Sampling 衰减 teacher forcing 概率 ──────────────
        p_tf = max(min_prob_r, decay(p_tf, epoch, gamma))
        # 随 epoch 增加，p_tf 逐渐从 1.0 降向 min_prob_r（如 0.0）
        # 前期：几乎全用真值质心（稳定训练）
        # 后期：逐渐用模型自预测的质心（对齐推断行为）

        for batch in dataloader(dataset):
            u_t, z_t1_gt, u_t1_gt, z_t2_gt = batch

            # ── Step 1：边界生成（Boundary Generation）────────────────
            # 用全零区域引导做一次前向，估算当前 patch 的宏观质心
            # 注意：这里传入的是 zeros，不是真值！
            X_hat_dummy, _ = forward(u_t, Z_zeros)
            # 拿到更新后的 H_x_past，再做边界解码
            Z_hat_t1 = boundary_decode(H_x_past_from_above)  # (M, P, C)

            # ── Step 2：Scheduled Sampling ─────────────────────────────
            # 以概率 p_tf 使用真值质心，以 1-p_tf 使用模型估算质心
            m = Bernoulli(p_tf).sample()
            Z_input = m * z_t1_gt + (1 - m) * stop_gradient(Z_hat_t1)
            # stop_gradient：边界估算部分不参与主路径的梯度计算

            # ── Step 3：主路径预测 ───────────────────────────────────
            X_hat_t1, Z_hat_t2 = forward(u_t, Z_input)
            # X_hat_t1: (N, P, C)  预测的下一 patch 节点状态
            # Z_hat_t2: (M, P, Q)  预测的再下一 patch 区域质心（多分位数）

            # ── Step 4：联合损失 ─────────────────────────────────────
            # 节点级 Huber loss（对异常值鲁棒）
            L_x  = huber_loss(X_hat_t1, u_t1_gt)

            # 区域级 Pinball loss（多分位数，建模不确定性）
            L_z2 = pinball_loss(Z_hat_t2, z_t2_gt, quantiles)

            # 边界重建 Pinball loss（Z_hat_t1 也用分位数输出，和 z_t1_gt 对齐）
            L_bd = pinball_loss(Z_hat_t1_quantiles, z_t1_gt, quantiles)

            loss = L_x + lambda_1 * L_z2 + lambda_2 * L_bd

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
```

---

## 阶段五：推断流程（自回归滚动预测）

**关键：推断时没有任何未来真值，完全依赖边界解码器自举。**

```python
def inference(X_past_init, S, total_steps_H, patch_size_P, model):
    """
    X_past_init: (N, L, C)  — 初始历史窗口
    total_steps_H: 总预测步数（= k * P）
    """

    predictions = []
    X_context = X_past_init  # 滑动历史窗口，初始为真实历史

    for step in range(0, total_steps_H, patch_size_P):

        # ── Step 1：边界解码——用历史估算当前 patch 的宏观质心 ───────
        # 先用全零引导做一次前向拿到节点 token
        _, _ = forward(X_context, Z_zeros)
        Z_guide = boundary_decode(H_x_past)       # (M, P, C)，取中位数分位数

        # ── Step 2：主路径预测 ─────────────────────────────────────
        X_hat_next, Z_hat_next2 = forward(X_context, Z_guide)
        # X_hat_next: (N, P, C)  本 patch 的预测节点状态
        # Z_hat_next2: (M, P, Q) 下一 patch 的区域质心预测（备用）

        predictions.append(X_hat_next)

        # ── Step 3：滑动窗口更新 ──────────────────────────────────
        # 把预测结果拼入历史窗口，为下一步提供上下文
        X_context = concat([X_context[:, P:, :], X_hat_next], dim=1)
        # 可选：用 Z_hat_next2 的中位数作为下一步的初始宏观引导（nested 自回归）

    return concat(predictions, dim=1)  # (N, H, C)
```

---

## 整体数据流一览

```
═══════════════════════════════════════════════════════════════════
离线（一次性）
───────────────────────────────────────────────────────────────────
X_train (T,N,C)
  → 分 chunk → 高斯亲和矩阵 W (N,N)
  → 归一化 Laplacian L_sym
  → 最小 M 个特征向量 U_M (N,M)
  → K-means → 分配矩阵 S (N,M)
  → 平均池化 → 质心序列 Z_proto (M,T)

═══════════════════════════════════════════════════════════════════
训练时（每个 batch）
───────────────────────────────────────────────────────────────────
输入:
  u_t (N,L,C)      ← 历史节点序列
  z_{t+1} (M,P,C)  ← 当前 patch 真实质心（从 Z_proto 切片）
  u_{t+1} (N,P,C)  ← 当前 patch 真实节点（监督信号）
  z_{t+2} (M,P,C)  ← 下一 patch 真实质心（监督信号）

前向:
  u_t + zeros  →  forward()  →  boundary_decode()  →  Ẑ_{t+1}  (边界估算)
  p_tf 采样:  Z̃_{t+1} = m·z_{t+1} + (1-m)·stop_grad(Ẑ_{t+1})
  u_t + Z̃_{t+1}  →  forward()  →  X̂_{t+1}, Ẑ_{t+2}

损失:
  L = Huber(X̂_{t+1}, u_{t+1})
    + λ₁ · Pinball(Ẑ_{t+2}, z_{t+2})
    + λ₂ · Pinball(Ẑ_{t+1}, z_{t+1})

═══════════════════════════════════════════════════════════════════
推断时（自回归 k 步）
───────────────────────────────────────────────────────────────────
step 0: u_t + zeros → boundary_decode → Ẑ_{t+1}
             u_t + Ẑ_{t+1} → X̂_{t+1}, Ẑ_{t+2}
step 1: u_{t+1}(=X̂_{t+1}) + Ẑ_{t+2}（或重新 boundary decode）→ X̂_{t+2}, ...
  ...
输出: X̂_{t+1:t+H}  (N, H, C)
═══════════════════════════════════════════════════════════════════
```

---

## 几处容易混淆的细节

**Q1：boundary decoder 和主路径 forward 用的是同一套权重吗？**

不完全是。`Proj_bd` 是专用投影头，Cross-Scale Interaction 的权重共享，但解码头分开。边界解码是把 `H_zeros_z`（零向量）送进交叉注意力的 Query 端，主路径是把真实/估算的 `H_z_fut` 送进去——网络结构相同，但 Query 的输入不同。

**Q2：Scheduled Sampling 的 `stop_gradient` 是怎么起作用的？**

`stop_gradient(Ẑ_{t+1})` 意味着当 $m=0$ 时，混合后的 $\tilde{Z}_{t+1}$ 对边界解码器输出 $\hat{Z}_{t+1}$ 不传递梯度。这样 $\mathcal{L}_x$（主预测损失）不会通过边界路径反向传播，防止两条路径的梯度互相干扰。$\mathcal{L}_{\rm bd}$ 则单独监督边界解码器。

**Q3：推断时是用 `Z_hat_next2` 直接作为下一步的宏观引导，还是再做一次 boundary decode？**

论文描述是**两者混合**："reconstructed $\hat{Z}_{t+1:t+P}$ serves as the structural anchor" + "predicted regional states are recursively used as guidance"。即：第一步用 boundary decode 冷启动，后续步骤用上一步 `Proj_z` 输出的 `Z_hat_next2`（取中位数）作为引导，形成 nested 自回归环路。这也是"Nested"命名的由来。

**Q4：分位数回归的输出维度是什么？**

区域头输出形状是 `(M, P, Q)`，其中 $Q$ 为分位数个数（如 $Q=3$，对应 $\tau \in \{0.1, 0.5, 0.9\}$）。推断时取 $\tau=0.5$ 的切片作为确定性引导；$[0.1, 0.9]$ 区间宽度反映模型对该区域、该时刻预测的不确定性。
