# preprocess — 数据预处理与 Benchmark 构建

将原始卫星数据集转换为统一的 Zarr + Parquet 格式，并生成训练/验证/测试集划分。

## 环境要求

**Python 3.12**（zarr / numcodecs 暂不兼容 Python 3.14）

```bash
/path/to/python3.12 -m pip install -r preprocess/requirements.txt
```

推荐用 pyenv 管理版本：

```bash
pyenv install 3.12.9
/Users/wuaijia/.pyenv/versions/3.12.9/bin/python3 -m pip install -r preprocess/requirements.txt
```

---

## 数据目录结构

```
data/
├── raw/                            # 原始下载文件，不动
│   └── digital_typhoon/
│       └── WP/
│           ├── aux_data.csv
│           └── image/<typhoon_id>/*.h5
├── processed/                      # 第一步输出
│   └── digital_typhoon/
│       ├── images.zarr/            # (N, 1, H, W) float32 亮温（K）
│       └── metadata.parquet        # 每帧元数据，frame_idx 对应 zarr 第 0 轴
└── benchmark/                      # 第二步输出
    ├── typhoon_prediction/
    │   ├── config.yaml             # 预设参数（可复现）
    │   ├── train.parquet
    │   ├── val.parquet
    │   └── test.parquet
    └── typhoon_trajectory/         # typhoon_trajectory 预设
        ├── images.zarr/            # (N, 1, 1000, 1000) 或 (N, 10, 1000, 1000)
        ├── metadata.parquet        # frame_idx + typhoon_id + lat/lon/pressure/grade
        ├── config.yaml
        ├── train.parquet
        ├── val.parquet
        └── test.parquet
```

---

## 第一步：原始数据 → Zarr + Parquet

脚本：`preprocess/preprocess.py`

### 快速开始

```bash
# 全部默认：自动识别数据集，台风中心裁剪，256×256，1 小时
python3 preprocess/preprocess.py

# 台风中心裁剪，128×128，3 小时
python3 preprocess/preprocess.py --crop-mode typhoon --spatial 128 --temporal 3h

# 区域裁剪（西太平洋），256×256
python3 preprocess/preprocess.py --crop-mode region --region west_pacific --spatial 256

# 覆盖已有输出重新处理
python3 preprocess/preprocess.py --overwrite
```

### 全部 CLI 参数

| 参数 | 简写 | 可选值 | 默认 | 说明 |
|------|------|--------|------|------|
| `--dataset` | `-d` | `digital_typhoon` / `auto` | `auto` | 数据集，`auto` 自动检测 |
| `--raw-dir` | | 路径 | `data/raw/<dataset>/` | 原始数据目录 |
| `--out-dir` | | 路径 | `data/processed/<dataset>/` | 输出目录 |
| `--crop-mode` | `-c` | `typhoon` / `region` / `global` | `typhoon` | 裁剪模式 |
| `--region` | `-r` | 见下表 | — | 区域名（`region` 模式必填）|
| `--spatial` | `-s` | `native` / `64` / `128` / `256` | `256` | 输出图像分辨率 |
| `--temporal` | `-t` | `native` / `1h` / `3h` / `6h` | `1h` | 输出时间分辨率 |
| `--overwrite` | | — | 否 | 覆盖已有输出 |
| `--list-regions` | | — | — | 打印可用区域列表并退出 |
| `--list-datasets` | | — | — | 打印支持的数据集并退出 |

### 裁剪模式说明

| 模式 | 说明 |
|------|------|
| `typhoon` | 使用 Digital Typhoon 已有的台风中心裁剪，直接 resize 到目标分辨率 |
| `region` | 按预定义地理区域裁剪，需指定 `--region`；帧不覆盖目标区域时输出 ERROR |
| `global` | 全球视野直通（仅限固定格点数据集如 GOES-16 全圆盘；Digital Typhoon 不支持）|

### 可用区域（`--region`）

```
west_pacific      lat 0–50   lon 100–180
east_pacific      lat 0–50   lon 180–260
north_atlantic    lat 5–60   lon 260–360
indian_ocean      lat -30–30 lon 40–110
south_pacific     lat -50–0  lon 150–230
east_asia         lat 15–55  lon 100–150
southeast_asia    lat -10–30 lon 95–145
australia         lat -45–0  lon 110–160
```

### 时间/空间重采样规则

- **降采样**（目标分辨率 < 原始）：对窗口内帧取均值
- **升采样**（目标分辨率 > 原始）：相邻帧之间线性插值
- **缺失帧**：自动从相邻帧线性插值补全

### 输出格式说明

**`images.zarr`**：shape `(N, 1, H, W)`，dtype `float32`，压缩 zstd。Channel 维度保留为 1，便于后续多波段扩展。

**`metadata.parquet`**：每行对应一帧，`frame_idx` 列即 zarr 第 0 轴下标。

| 列 | 说明 |
|----|------|
| `frame_idx` | zarr 索引（用此列切片取图像）|
| `typhoon_id` | 台风编号 |
| `timestamp` | ISO 格式时间戳（UTC）|
| `lat` / `lon` | 台风中心坐标 |
| `pressure` | 中心气压（hPa）|
| `wind` | 最大风速（kt）|
| `grade` | 强度等级（2–7）|
| `interpolated` | 是否为插值补全帧 |
| `crop_mode` / `region` | 本次处理参数 |

---

## 第二步：Processed → Benchmark 划分

脚本：`preprocess/make_benchmark.py`

### 快速开始

```bash
# 全部默认：自动识别数据集和预设
python3 preprocess/make_benchmark.py

# 指定预设
python3 preprocess/make_benchmark.py --preset typhoon_prediction

# 覆盖已有输出
python3 preprocess/make_benchmark.py --overwrite

# 查看所有预设
python3 preprocess/make_benchmark.py --list-presets
```

### 全部 CLI 参数

| 参数 | 简写 | 默认 | 说明 |
|------|------|------|------|
| `--dataset` | `-d` | 自动检测 | processed 数据集名 |
| `--preset` | `-p` | 自动匹配 | benchmark 预设名 |
| `--processed-dir` | | `data/processed/<dataset>/` | processed 数据目录 |
| `--out-dir` | | `data/benchmark/<preset>/` | 输出目录 |
| `--overwrite` | | 否 | 覆盖已有输出 |
| `--list-presets` | | — | 打印可用预设并退出 |

### 当前预设

**`typhoon_prediction`**

按年份划分，过滤序列长度不足的台风：

| 子集 | 年份 |
|------|------|
| train | 1978–2012 |
| val | 2013–2017 |
| test | 2018–2022 |

输入窗口：6 帧（6 h），预测步长：最多 12 帧（12 h）。

---

**`typhoon_trajectory`**

从 Digital Typhoon 元数据出发，按时间戳从 NOAA S3 拉取对应 Himawari-8/9 全圆盘原始图像，提取红外波段后写入独立的 Zarr store。

#### 数据流

```
Digital Typhoon metadata (timestamp / typhoon_id / lat / lon / pressure / grade)
    ↓  对齐到最近 10 分钟 Himawari 扫描时刻
Himawari S3 (noaa-himawari8 / noaa-himawari9，匿名公开)
    AHI-L1b-FLDK/YYYY/MM/DD/HHMM/HS_H0X_*_B13_FLDK_R20_S{01-10}10.DAT.bz2
    ↓  satpy ahi_hsd reader → 亮温（K），原始 5500×5500
    ↓  block-averaging 降采样 → 1000×1000（每 5×5 像素均值）
    ↓  跳过 S3 上不存在的帧（Himawari-8 2015-07 前无数据）
benchmark/typhoon_trajectory/
    images.zarr/       # (N, 1, 1000, 1000) float32 单波段
                       # (N, 10, 1000, 1000) float32 多波段（B07–B16）
    metadata.parquet   # frame_idx + typhoon_id + lat/lon/pressure/grade
    train/val/test.parquet
    config.yaml
```

#### 年份划分

| 子集 | 年份 |
|------|------|
| train | 2015–2016（Himawari-8 运行初期） |
| val | 2017–2018 |
| test | 2019–2022 |

#### 波段模式

| 模式 | zarr shape | 描述 |
|------|-----------|------|
| `singleband`（默认） | `(N, 1, 1000, 1000)` | 仅 B13（10.4 µm），最接近 Digital Typhoon 原通道 |
| `multiband` | `(N, 10, 1000, 1000)` | B07–B16（全部热红外波段） |

波段下标（multiband 模式）对应 `B07 B08 B09 B10 B11 B12 B13 B14 B15 B16`。

#### 快速开始

```bash
# 安装额外依赖（satpy / s3fs）
python3.12 -m pip install -r preprocess/requirements.txt

# 单波段（B13）
python3 preprocess/make_benchmark.py --preset typhoon_trajectory

# 多波段（B07–B16）
python3 preprocess/make_benchmark.py --preset typhoon_trajectory --mode multiband

# 本地缓存 HSD 文件，避免重复下载
python3 preprocess/make_benchmark.py --preset typhoon_trajectory \
    --himawari-cache-dir /path/to/hsd_cache

# 覆盖已有输出
python3 preprocess/make_benchmark.py --preset typhoon_trajectory --overwrite
```

#### 读取示例

```python
import zarr
import pandas as pd
import numpy as np

# 加载索引
train = pd.read_parquet("data/benchmark/typhoon_trajectory/train.parquet")

# 筛选强台风
strong = train[train["grade"] >= 5]

# 读取对应帧（单波段）
z = zarr.open("data/benchmark/typhoon_trajectory/images.zarr", "r")
images = z[strong["frame_idx"].tolist(), 0]     # (N, 1000, 1000), float32, Kelvin

# 读取对应帧（多波段，通道下标 0=B07 … 6=B13）
images_ir = z[strong["frame_idx"].tolist()]     # (N, 10, 1000, 1000)
b13 = images_ir[:, 6]                           # (N, 1000, 1000)
```

#### 注意事项

- Himawari-8 于 2015 年 7 月投入运营，因此 Digital Typhoon 1978–2014 年的帧全部被跳过。
- 全圆盘每次扫描由 10 个 HSD 分段文件组成，`satpy` 自动拼接；任意分段缺失则该帧跳过。
- 单帧下载约 50 MB（10 个压缩分段），首次运行耗时取决于网速；建议配合 `--himawari-cache-dir` 缓存。
- `multiband` 模式每帧下载约 500 MB，总存储量显著增大，请预留足够磁盘空间。

### 读取 Benchmark 数据（示例）

```python
import zarr
import pandas as pd

# 加载索引
train = pd.read_parquet("data/benchmark/typhoon_prediction/train.parquet")

# 按条件筛选
strong = train[train["grade"] >= 5]  # 强台风以上

# 用 frame_idx 读取图像
z = zarr.open("data/processed/digital_typhoon/images.zarr", "r")
images = z[strong["frame_idx"].tolist(), 0]  # (N, H, W)
```

---

## 扩展指南

### 接入新数据集

1. 在 `preprocess/readers/` 下新建 `<dataset>.py`，实现：
   - `detect(raw_dir) -> bool`：判断目录是否为该数据集
   - `load_metadata(raw_dir) -> pd.DataFrame`：读取元数据
   - `load_image(path) -> np.ndarray`：读取单帧图像（float32，单位 K）

2. 在 `preprocess/preprocess.py` 的 `DATASET_REGISTRY` 中注册：

```python
DATASET_REGISTRY["goes16"] = {
    "raw_subdir":        "goes16",
    "src_interval_h":    0.1667,   # 10 分钟
    "src_resolution_km": 2.0,
    "native_hw":         (2000, 3000),
}
```

3. 在 `process_digital_typhoon` 下仿照实现 `process_goes16`，并在 `main()` 的 dispatch 处添加分支。

### 添加新区域

在 `preprocess/crop_modes.py` 的 `REGIONS` 字典中添加一行：

```python
"bay_of_bengal": (5, 25, 80, 100),   # (lat_min, lat_max, lon_min, lon_max)
```

### 添加新 Benchmark 预设

1. 在 `preprocess/make_benchmark.py` 中实现新的 `split_fn` 函数。

   - **仅划分已有 zarr**（参考 `split_typhoon_prediction`）：函数签名 `(meta, **params) → (train, val, test)`。
   - **自行写入 zarr + metadata**（参考 `split_typhoon_trajectory`）：函数签名多接收 `out_dir / processed_dir / overwrite` 三个参数，并在 `_SELF_WRITING_PRESETS` 集合中注册该预设名。

2. 在 `PRESET_REGISTRY` 中注册：

```python
PRESET_REGISTRY["convection_nowcast"] = {
    "description": "...",
    "datasets":    ["goes16", "fy4a"],
    "split_fn":    "split_convection_nowcast",
    "params":      { ... },
}
```

3. 将新函数加入 `SPLIT_FNS` 调度表。
