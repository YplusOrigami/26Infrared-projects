# W1进度汇报

## 1. 技术调研

### 1.1 ConvLSTM

- Shi et al., *NeurIPS 2015*："ConvLSTM: A machine learning approach for precipitation nowcasting"

ConvLSTM 将 LSTM 与卷积操作融合，能够同时捕捉时序动态和空间结构，是时空预测的奠基性方法。

**缺陷**：逐步预测时像素级 MSE 损失导致预测图像模糊化，随预测步长加剧。

**具体数据**：在 Digital Typhoon 数据集上，ConvLSTM 两阶段流水线（ConvLSTM预测图像帧 → ResNet18 估计气压）的 12 小时气压预报 RMSE 从 t=1 的 **10.24±0.73 hPa** 增长至 t=12 的 **14.69±0.91 hPa**，论文原文将增长归因于"predicted images blur"。


### 1.2 Transformer——时序依赖建模

- Liu et al., *AMS AIES* ："Transformer-based nowcasting of radar composites from satellite images for severe weather"（EF Sat2Rad，arxiv 2310.19515）

EF Sat2Rad 是基于 Earthformer 修改的 Transformer 模型，仅使用 GOES ABI C09（6.9 µm 水汽）、C13（10.3 µm IR 窗区）和 GLM 闪电计数，不使用任何地面雷达输入，预测未来 2 小时 NEXRAD VIL 雷达组合。

**已验证结论**：EF Sat2Rad 在 FSS 所有阈值（0.78–12.14 kg/m²）和空间尺度（5 km、11 km）上，在 0–120 分钟所有提前量处均优于 3D U-Net 基线；Transformer 退化更慢，显示更强的长程时序建模能力。

**局限**：仅在 SEVIR 数据集（美国大陆严重天气事件，2018–2019）上评估；单一基线比较；非对流或非美国大陆场景泛化性未验证。

### 1.3 扩散模型——生成式临近预报

#### FY-4A 强对流临近预报（DDMS，4 小时）

- arxiv 2404.10512："Four-hour thunderstorm nowcasting using deep diffusion models of satellite (DDMS)"[[5]](#ref5)

DDMS 是**首个实现 4 小时提前量**有效对流临近预报的深度学习系统，基于风云四号 FY-4A 地球静止卫星亮温数据，优于此前 AI 方法和数值天气预报模型。

### 1.4 时空图网络（GNN）与神经算子

- Lam et al., *Science*（2023）："Learning skillful medium-range global weather forecasting"（arxiv 2212.12794）

GraphCast 使用编码-处理-解码的 GNN 架构（多网格图），在 ERA5 上训练，**在 2760 个变量×提前量组合中的 90.0% 上超越 ECMWF HRES**。是将 GNN 应用于全球气象预报的标志性工作。

---

## 2. 数据集

### 2.1 验证用数据集：Digital Typhoon Dataset

数据量小（～50GB），可用作前期验证工作

- Kitamoto et al., *NeurIPS 2023 Datasets and Benchmarks Spotlight*（arxiv 2311.02665）

| 属性 | 数值|
|------|----------------------|
| 时间跨度 | 1978–2022（44 个季节，V1；V2 延伸至 2023 年） |
| 台风数量 | 1,099（V1）/ 1,116（V2） |
| 图像帧数 | 189,364 幅红外卫星图像 |
| 空间分辨率 | ~5 km |
| 时间分辨率 | 1 小时 |
| 区域 | 西北太平洋（100–180°E） |
| 特点 | 现存时间跨度最长的台风卫星图像数据集 |

数据集包含三个标准 benchmark 任务：台风位置预测、强度（气压）预测、12 小时轨迹和强度预报。可从 Hugging Face（torchgeo/digital_typhoon）获取。

---

### 2.2 数据源（待补充）

| 数据集 | 传感器 | 时间分辨率 | 说明 |
|--------|--------|-----------|------|
| GOES-16/18 ABI | 美国地球静止卫星 | 5–10 分钟 | AWS Open Data 免费开放，16 个波段 |
| FY-4A/B AGRI | 风云四号 | 15 分钟（全圆盘）/ 5 分钟（区域） |-|
| Himawari-8/9 AHI | 葵花卫星 | 10 分钟 | 16 个波段，JAXA/JMA |-｜

---

## 3. 计划
### P1：数据与基准建设（第1周）

**目标**：构建长时预测 Benchmark 配置文件。

用接口层实现数据格式统一，先用Digital Typhoon验证接口，再进一步扩展至其他数据集

---

### P2：基线模型实现与对比（第2周）

**目标**：实现并对比上述 3-4 个基线模型。


---

### P3：LLM agent框架搭建

**目标**：构建一个 Agent 辅助实验管理脚本或原型界面。

#### Agent 功能设计

```
┌─────────────────────────────────────────┐
│           LLM Agent（调度层）             │
│                                        │
│  ① 接收任务描述（自然语言）                │
│  ② 检索数据版本 / 选择模型               │
│  ③ 生成实验配置（YAML）                  │
│  ④ 调用训练/评估脚本                    │
│  ⑤ 读取指标，生成比较报告               │
│  ⑥ 记录实验日志 + 错误诊断              │
└─────────────────────────────────────────┘
```

#### 技术栈

- **Agent 框架**：API + 工具调用（Tool Use）
- **长期记忆**：基于文件的实验日志（JSON / Markdown），记录数据版本、模型参数、评估结果
- **任务执行**：Python 子进程调用训练脚本；结果 CSV 自动回传给 Agent
- **界面**（可选）：Gradio 或 Streamlit 简单前端


---

### P4 前端、可视化与具体案例分析

**目标**：做一个前端；完成预测的可视化；完成 1 个案例报告，展示预测序列、误差增长、提前量与不确定性。

---

## 4. W1进度

- 下载digital typhoon数据集
- 编写一个数据预处理系统，将数据集统一转换组织为 Zarr（图像）+ Parquet（元数据）形式，方便后续训练
- 支持时间、空间分辨率转换（最近邻/线性插值）；支持根据往年台风中心坐标裁剪/大陆、大洋区域裁剪/导出全球图像
- 构建 benchmark 流程：pandas 查询 parquet，如筛选某年份、强度等级、台风，拿到 frame_idx 列表，用这些下标去 zarr 里切片取图像