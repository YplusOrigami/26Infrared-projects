#!/usr/bin/env bash
# train.sh — one-shot training script for ConvLSTM and Transformer baselines
#
# Recommended environment
# -----------------------
#   Python  : 3.12  (3.11–3.13 all work)
#   PyTorch : 2.2+  (tested on 2.13; CUDA 12.x image: pytorch/pytorch:2.4.0-cuda12.1-cudnn9-runtime)
#
# Required packages (installed automatically if missing):
#   torch torchvision  — deep learning
#   numpy>=1.26        — array ops
#   pandas>=2.0        — metadata / parquet
#   pyarrow            — parquet backend
#   zarr>=2.16,<3      — image store  (zarr 3.x also works)
#   numcodecs          — zarr compression (zstd)
#   pyyaml             — config.yaml
#
# Usage:
#   bash train.sh               # train both models with defaults
#   bash train.sh convlstm      # train ConvLSTM only
#   bash train.sh transformer   # train Transformer only
#   EPOCHS=50 BATCH=8 bash train.sh
#   DEVICE=cuda bash train.sh
#
# Environment variables (all optional):
#   EPOCHS    number of training epochs              (default: 50)
#   BATCH     ConvLSTM batch size                    (default: 128, ~17GB, ~3h/50ep)
#   BATCH_TF  Transformer batch size                 (default: 24,  ~21GB, ~11h/50ep)
#   LR_CLSTM  ConvLSTM learning rate                 (default: 3e-3)
#   LR_TF     Transformer learning rate              (default: 3e-3)
#   LAM       scalar loss weight λ                   (default: 10)
#   DEVICE    cpu / cuda / mps / auto                (default: cuda)
#   LOG_DIR   directory for log files                (default: logs/)
#   CKPT_DIR  checkpoint directory                   (default: models/checkpoints/)
#   TF_DIM    Transformer feature dim                (default: 128)
#   TF_BLOCKS Transformer number of cuboid blocks    (default: 6)
#   TF_HEADS  Transformer attention heads            (default: 8)
#   TF_T_WIN  Transformer temporal window size       (default: 2)
#   TF_WIN    Transformer spatial window size        (default: 8)
#   SKIP_DEPS set to 1 to skip pip install           (default: 0)

set -euo pipefail

# ── Resolve project root ──────────────────────────────────────────────────────
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# ── Hyperparameters ───────────────────────────────────────────────────────────
EPOCHS="${EPOCHS:-50}"
BATCH="${BATCH:-128}"        # ConvLSTM batch  (~17 GB on RTX 5090, ~3h/50ep)
BATCH_TF="${BATCH_TF:-24}"   # Transformer batch (~21 GB on RTX 5090, ~11h/50ep)
LR_CLSTM="${LR_CLSTM:-3e-3}" # scaled from 1e-3 for batch=128 (linear rule ×3)
LR_TF="${LR_TF:-3e-3}"       # scaled from 5e-4 for batch=24  (linear rule ×6)
LAM="${LAM:-10}"
DEVICE="${DEVICE:-cuda}"
LOG_DIR="${LOG_DIR:-logs}"
CKPT_DIR="${CKPT_DIR:-models/checkpoints}"
SKIP_DEPS="${SKIP_DEPS:-0}"

# ── Transformer architecture ───────────────────────────────────────────────────
# Default dim=64 keeps training to ~11h on RTX 5090.
# For a longer run: TF_DIM=128 TF_BLOCKS=6 TF_HEADS=8 BATCH_TF=8 bash train.sh transformer
TF_DIM="${TF_DIM:-64}"
TF_BLOCKS="${TF_BLOCKS:-4}"
TF_HEADS="${TF_HEADS:-4}"
TF_T_WIN="${TF_T_WIN:-2}"
TF_WIN="${TF_WIN:-8}"

mkdir -p "$LOG_DIR" "$CKPT_DIR"

# ── Python interpreter ────────────────────────────────────────────────────────
PYTHON=""
for candidate in python3 python python3.12 python3.11; do
    if command -v "$candidate" &>/dev/null && \
       "$candidate" -c "import sys; assert sys.version_info >= (3,11)" 2>/dev/null; then
        PYTHON="$candidate"
        break
    fi
done
if [[ -z "$PYTHON" ]]; then
    echo "ERROR: Python 3.11+ not found. Install it or activate your venv/conda env." >&2
    exit 1
fi

# ── Dependency install ────────────────────────────────────────────────────────
if [[ "$SKIP_DEPS" != "1" ]]; then
    echo "Checking / installing dependencies..."
    "$PYTHON" -m pip install --quiet --upgrade pip

    # torch: only install if missing (lets the user keep their CUDA build)
    if ! "$PYTHON" -c "import torch" 2>/dev/null; then
        echo "  Installing PyTorch (CPU build — for GPU, install manually first)..."
        "$PYTHON" -m pip install --quiet torch torchvision --index-url https://download.pytorch.org/whl/cpu
    fi

    "$PYTHON" -m pip install --quiet \
        "numpy>=1.26" \
        "pandas>=2.0" \
        "pyarrow" \
        "zarr>=2.16" \
        "numcodecs" \
        "pyyaml"

    echo "  Dependencies OK."
    echo ""
fi

echo "Python : $($PYTHON --version)"
echo "Torch  : $($PYTHON -c 'import torch; print(torch.__version__)')"
echo "CUDA   : $($PYTHON -c 'import torch; print(torch.version.cuda or "n/a")')"
echo ""

# ── Which models to train ─────────────────────────────────────────────────────
TARGET="${1:-both}"   # convlstm | transformer | both

# ── Helpers ───────────────────────────────────────────────────────────────────
timestamp() { date "+%Y%m%d_%H%M%S"; }

run_model() {
    local name="$1"; shift
    local log="$LOG_DIR/${name}_$(timestamp).log"
    echo "════════════════════════════════════════════════════════"
    echo "  Training  : $name"
    echo "  Log       : $log"
    echo "  Epochs    : $EPOCHS   Batch(ConvLSTM): $BATCH   Batch(TF): $BATCH_TF   Device: $DEVICE"
    echo "════════════════════════════════════════════════════════"
    "$PYTHON" "$@" 2>&1 | tee "$log"
    echo ""
    echo "✓  $name done  →  $log"
    echo ""
}

# ── Transformer ───────────────────────────────────────────────────────────────
if [[ "$TARGET" == "transformer" || "$TARGET" == "both" ]]; then
    run_model transformer \
        models/transformer_baseline.py \
        --epochs     "$EPOCHS" \
        --batch-size "$BATCH_TF" \
        --lr         "$LR_TF" \
        --lam        "$LAM" \
        --dim        "$TF_DIM" \
        --n-blocks   "$TF_BLOCKS" \
        --n-heads    "$TF_HEADS" \
        --t-win      "$TF_T_WIN" \
        --win-size   "$TF_WIN" \
        --device     "$DEVICE" \
        --ckpt-dir   "$CKPT_DIR"
fi

# ── ConvLSTM ──────────────────────────────────────────────────────────────────
if [[ "$TARGET" == "convlstm" || "$TARGET" == "both" ]]; then
    run_model convlstm \
        models/convlstm_baseline.py \
        --epochs     "$EPOCHS" \
        --batch-size "$BATCH" \
        --lr         "$LR_CLSTM" \
        --lam        "$LAM" \
        --device     "$DEVICE" \
        --ckpt-dir   "$CKPT_DIR"
fi

# ── Summary ───────────────────────────────────────────────────────────────────
echo "════════════════════════════════════════════════════════"
echo "  All done.  Checkpoints:"
ls -lh "$CKPT_DIR"/*.pt 2>/dev/null || echo "  (none found)"
echo "  Logs:"
ls -lh "$LOG_DIR"/*.log 2>/dev/null | tail -4
echo "════════════════════════════════════════════════════════"

