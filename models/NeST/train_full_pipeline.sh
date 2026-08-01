
#!/bin/bash
# NeST 完整训练流水线（快速版）
#
# Step 1: 预训练 NodeEncoder（masked reconstruction，MAE 风格）
# Step 2: 离线编码 node features（encode_node_features.py）
# Step 3: 离线编码 macro features（encode_macro_features.py）
# Step 4: 主训练（train_fast.py，跳过训练循环中的两个 Encoder 前向）
#
# 用法：
#   bash models/NeST/train_full_pipeline.sh
#   tmux new-session -d -s train -x 220 -y 50 \; \
#     send-keys -t train "cd /root/autodl-tmp/26Infrared-projects && \
#     bash models/NeST/train_full_pipeline.sh 2>&1 | tee logs/NeST/pipeline.log" Enter

set -e
cd "$(dirname "$0")/../.."

CKPT_DIR="models/checkpoints/NeST"
MAC_CKPT="$CKPT_DIR/mae_encoder_only.pt"
NODE_CKPT="$CKPT_DIR/node_encoder_only.pt"
NODE_ZARR="data/processed/digital_typhoon/node_features.zarr"
MACRO_ZARR="data/processed/digital_typhoon/macro_features.zarr"
LOG_DIR="logs/NeST"

mkdir -p "$CKPT_DIR" "$LOG_DIR"

echo "=============================================="
echo "NeST 完整训练流水线  $(date '+%Y-%m-%d %H:%M:%S')"
echo "=============================================="

# 检查 MacroEncoder 权重
if [ ! -f "$MAC_CKPT" ]; then
    echo "错误：MacroEncoder 权重不存在：$MAC_CKPT"
    echo "请先运行 python models/NeST/pretrain_encoder.py"
    exit 1
fi

# ── Step 1: NodeEncoder 预训练 ────────────────────────────────────────────────
echo ""
if [ -f "$NODE_CKPT" ]; then
    echo "=== Step 1: node_encoder_only.pt 已存在，跳过预训练 ==="
else
    echo "=== Step 1: NodeEncoder 预训练（masked reconstruction）==="
    python models/NeST/pretrain_node_encoder.py \
        --epochs 30 \
        --batch-size 32 \
        --lr 1e-3 \
        --d 64 \
        --patch-size 16 \
        --mask-ratio 0.75 \
        --lam-grad 1.0 \
        --save-every 10 \
        --num-workers 8
    echo "Step 1 完成：$NODE_CKPT"
fi

# ── Step 2: 离线编码 node features ───────────────────────────────────────────
echo ""
if [ -d "$NODE_ZARR" ]; then
    echo "=== Step 2: node_features.zarr 已存在，跳过编码 ==="
else
    echo "=== Step 2: 离线编码 node features（fp16，无压缩）==="
    python models/NeST/encode_node_features.py \
        --node-encoder-ckpt "$NODE_CKPT" \
        --batch-size 64 \
        --d 64
    echo "Step 2 完成：$NODE_ZARR"
fi

# ── Step 3: 离线编码 macro features ──────────────────────────────────────────
echo ""
if [ -d "$MACRO_ZARR" ]; then
    echo "=== Step 3: macro_features.zarr 已存在，跳过编码 ==="
else
    echo "=== Step 3: 离线编码 macro features（fp16，无压缩，~52 GB）==="
    python models/NeST/encode_macro_features.py \
        --encoder-ckpt "$MAC_CKPT" \
        --batch-size 128 \
        --c-mac 32
    echo "Step 3 完成：$MACRO_ZARR"
fi

# ── Step 4: 主训练（快速版）─────────────────────────────────────────────────
echo ""
echo "=== Step 4: NeST 主训练（快速版，两个 Encoder 均已离线编码）==="
python models/NeST/train_fast.py \
    --encoder-ckpt      "$MAC_CKPT" \
    --node-encoder-ckpt "$NODE_CKPT" \
    --node-zarr         "$NODE_ZARR" \
    --macro-zarr        "$MACRO_ZARR" \
    --epochs 60 \
    --batch-size 16 \
    --lr 6e-4 \
    --weight-decay 1e-4 \
    --lam-img  1.0 \
    --lam-ll   1.0 \
    --lam-mac  0.1 \
    --lam-grad 1.0 \
    --lam-fft  0.1 \
    --n-cross  4 \
    --K        4 \
    --save-every 10 \
    --num-workers 8

echo ""
echo "=============================================="
echo "全部完成  $(date '+%Y-%m-%d %H:%M:%S')"
echo "最佳权重: $CKPT_DIR/nest_fast_best.pt"
echo "=============================================="
