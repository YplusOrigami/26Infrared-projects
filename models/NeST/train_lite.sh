#!/bin/bash
# NeST-Lite 完整训练流水线
# 1. 离线编码（如果 encoded.zarr 不存在则跑）
# 2. MacroEncoder2 预训练
# 3. 冻结 encoder2，训练主模型

set -e
cd "$(dirname "$0")/../.."

CKPT_DIR="models/checkpoints/NeST"
ENC2_CKPT="$CKPT_DIR/macro_enc2_only.pt"

# ── Step 1: 离线编码 ─────────────────────────────────────────────────────────
if [ ! -d "data/processed/digital_typhoon/encoded.zarr" ]; then
    echo "=== Step 1: 离线编码 256x256 -> 64x64 ==="
    python models/NeST/encode_dataset.py
else
    echo "=== Step 1: encoded.zarr 已存在，跳过 ==="
fi

# ── Step 2: MacroEncoder2 预训练 ─────────────────────────────────────────────
echo "=== Step 2: MacroEncoder2 预训练 ==="
python models/NeST/pretrain_encoder2.py \
    --epochs 30 \
    --batch-size 256 \
    --lr 1e-3 \
    --lam-grad 1.0

# ── Step 3: 主模型训练（冻结 encoder2）───────────────────────────────────────
echo "=== Step 3: NeST-Lite 主训练（encoder2 已冻结）==="
python models/NeST/train_lite.py \
    --encoder2-ckpt "$ENC2_CKPT" \
    --epochs 60 \
    --batch-size 16 \
    --lr 6e-4 \
    --lam-lat 1.0 \
    --lam-ll 1.0 \
    --lam-mac 0.1 \
    --lam-grad 0.5

echo "=== 全部完成 ==="
