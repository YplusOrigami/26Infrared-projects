#!/usr/bin/env bash
# train_v1.sh — train ConvLSTM-v1, Transformer-v1, v2, v3
#
# Improvements vs train.sh
# ------------------------
#   - Scheduled sampling (ss_max=0.5, ramps 0→0.5 over training)
#   - Absolute lat/lon prediction head (no delta accumulation)
#   - lr: 5e-4 (was 3e-3)  — reduces gradient explosion frequency
#   - lam: 1   (was 10)    — balances img/meta loss scales
#   - ConvLSTM forget-gate bias init = 1
#
# v3 additions
# ------------
#   - Gradient loss (spatial finite-difference, lam_grad=1.0 default)
#   - FFT magnitude loss (ortho-normalised, lam_fft=0.1 default)
#   → combats MSE regression-to-mean blur in autoregressive rollout
#
# Usage
#   bash train_v1.sh                  # train all
#   bash train_v1.sh convlstm         # ConvLSTM-v1 only
#   bash train_v1.sh transformer      # Transformer-v1 only
#   bash train_v1.sh transformer_v2   # Transformer-v2 only
#   bash train_v1.sh transformer_v3   # Transformer-v3 only
#   EPOCHS=30 bash train_v1.sh transformer_v3
#   LAM_GRAD=2.0 LAM_FFT=0.2 bash train_v1.sh transformer_v3

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# ── Hyperparameters ───────────────────────────────────────────────────────────
EPOCHS="${EPOCHS:-50}"
BATCH="${BATCH:-128}"          # ConvLSTM batch  (~17 GB, ~3h/50ep on RTX 5090)
BATCH_TF="${BATCH_TF:-24}"     # Transformer-v1 batch (~21 GB, ~12h/50ep on RTX 5090)
BATCH_TF_V2="${BATCH_TF_V2:-8}" # Transformer-v2/v3 batch (Large(3,16,16) block 显存约 3x)
LR_CLSTM="${LR_CLSTM:-5e-4}"
LR_TF="${LR_TF:-5e-4}"
LR_TF_V2="${LR_TF_V2:-2e-4}"  # batch=8 vs v1 batch=24: 5e-4 × (8/24) ≈ 1.7e-4 → rounded to 2e-4
LAM="${LAM:-1}"
LAM_GRAD="${LAM_GRAD:-1.0}"    # v3: spatial gradient loss weight
LAM_FFT="${LAM_FFT:-0.1}"      # v3: FFT magnitude loss weight
SS_MAX="${SS_MAX:-0.5}"        # max scheduled-sampling probability
DEVICE="${DEVICE:-cuda}"
LOG_DIR="${LOG_DIR:-logs}"
CKPT_DIR="${CKPT_DIR:-models/checkpoints}"
SKIP_DEPS="${SKIP_DEPS:-0}"

# ── Transformer architecture ──────────────────────────────────────────────────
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
[[ -z "$PYTHON" ]] && { echo "ERROR: Python 3.11+ not found." >&2; exit 1; }

# ── Dependency install ────────────────────────────────────────────────────────
if [[ "$SKIP_DEPS" != "1" ]]; then
    echo "Checking / installing dependencies..."
    "$PYTHON" -m pip install --quiet --upgrade pip
    if ! "$PYTHON" -c "import torch" 2>/dev/null; then
        echo "  Installing PyTorch (CPU build — for GPU, install manually first)..."
        "$PYTHON" -m pip install --quiet torch torchvision \
            --index-url https://download.pytorch.org/whl/cpu
    fi
    "$PYTHON" -m pip install --quiet \
        "numpy>=1.26" "pandas>=2.0" "pyarrow" \
        "zarr>=2.16"  "numcodecs"   "pyyaml"
    echo "  Dependencies OK."
    echo ""
fi

echo "Python : $($PYTHON --version)"
echo "Torch  : $($PYTHON -c 'import torch; print(torch.__version__)')"
echo "CUDA   : $($PYTHON -c 'import torch; print(torch.version.cuda or "n/a")')"
echo ""

TARGET="${1:-both}"
# "both" now means all three models; legacy alias kept
[[ "$TARGET" == "both" ]] && TARGET="all"
timestamp() { date "+%Y%m%d_%H%M%S"; }

run_model() {
    local name="$1"; shift
    local lr_display="$1"; shift
    local log="$LOG_DIR/${name}_$(timestamp).log"
    echo "════════════════════════════════════════════════════════"
    echo "  Training  : $name"
    echo "  Log       : $log"
    echo "  Epochs    : $EPOCHS   lr: $lr_display   lam: $LAM   ss_max: $SS_MAX   Device: $DEVICE"    echo "════════════════════════════════════════════════════════"
    "$PYTHON" "$@" 2>&1 | tee "$log"
    echo ""
    echo "✓  $name done  →  $log"
    echo ""
}

# ── Transformer-v1 ───────────────────────────────────────────────────────────
if [[ "$TARGET" == "transformer" || "$TARGET" == "all" ]]; then
    run_model transformer_v1 "$LR_TF" \
        models/transformer_baseline_v1.py \
        --epochs     "$EPOCHS" \
        --batch-size "$BATCH_TF" \
        --lr         "$LR_TF" \
        --lam        "$LAM" \
        --ss-max     "$SS_MAX" \
        --dim        "$TF_DIM" \
        --n-blocks   "$TF_BLOCKS" \
        --n-heads    "$TF_HEADS" \
        --t-win      "$TF_T_WIN" \
        --win-size   "$TF_WIN" \
        --device     "$DEVICE" \
        --ckpt-dir   "$CKPT_DIR"
fi

# ── Transformer-v2 (6-block shift+axial, fixed architecture) ─────────────────
if [[ "$TARGET" == "transformer_v2" || "$TARGET" == "all" ]]; then
    run_model transformer_v2 "$LR_TF_V2" \
        models/transformer_baseline_v2.py \
        --epochs     "$EPOCHS" \
        --batch-size "$BATCH_TF_V2" \
        --lr         "$LR_TF_V2" \
        --lam        "$LAM" \
        --ss-max     "$SS_MAX" \
        --dim        "$TF_DIM" \
        --n-heads    "$TF_HEADS" \
        --device     "$DEVICE" \
        --ckpt-dir   "$CKPT_DIR"
fi

# ── Transformer-v3 (v2 arch + gradient + FFT magnitude loss) ─────────────────
if [[ "$TARGET" == "transformer_v3" || "$TARGET" == "all" ]]; then
    run_model transformer_v3 "$LR_TF_V2" \
        models/transformer_baseline_v3.py \
        --epochs     "$EPOCHS" \
        --batch-size "$BATCH_TF_V2" \
        --lr         "$LR_TF_V2" \
        --lam        "$LAM" \
        --lam-grad   "$LAM_GRAD" \
        --lam-fft    "$LAM_FFT" \
        --ss-max     "$SS_MAX" \
        --dim        "$TF_DIM" \
        --n-heads    "$TF_HEADS" \
        --device     "$DEVICE" \
        --ckpt-dir   "$CKPT_DIR"
fi

# ── ConvLSTM-v1 ───────────────────────────────────────────────────────────────
if [[ "$TARGET" == "convlstm" || "$TARGET" == "all" ]]; then
    run_model convlstm_v1 "$LR_CLSTM" \
        models/convlstm_baseline_v1.py \
        --epochs     "$EPOCHS" \
        --batch-size "$BATCH" \
        --lr         "$LR_CLSTM" \
        --lam        "$LAM" \
        --ss-max     "$SS_MAX" \
        --device     "$DEVICE" \
        --ckpt-dir   "$CKPT_DIR"
fi

# ── Summary ───────────────────────────────────────────────────────────────────
echo "════════════════════════════════════════════════════════"
echo "  All done.  Checkpoints:"
ls -lh "$CKPT_DIR"/*_v{1,2,3}*.pt 2>/dev/null || echo "  (none found)"
echo "  Logs:"
ls -lh "$LOG_DIR"/*.log 2>/dev/null | tail -5
echo "════════════════════════════════════════════════════════"
