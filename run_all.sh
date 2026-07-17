#!/usr/bin/env bash
# run_all.sh — rechunk zarr then train both models end-to-end
#
# Usage:
#   nohup bash run_all.sh > logs/run_all.log 2>&1 &
#   tail -f logs/run_all.log

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

mkdir -p logs

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"; }

# ── Step 1: Rechunk zarr ──────────────────────────────────────────────────────
log "=== Step 1/3: Rechunking zarr (chunk 20→1, fixing path nesting) ==="
python3 preprocess/rechunk_zarr.py --overwrite

log "=== Step 1 done ==="

# ── Step 2 & 3: Train ─────────────────────────────────────────────────────────
log "=== Step 2/3: Training (Transformer then ConvLSTM) ==="
SKIP_DEPS=1 bash train.sh both

log "=== All done ==="
