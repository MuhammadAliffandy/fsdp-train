#!/usr/bin/env bash
set -euo pipefail
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"
if [[ "${CONDA_DEFAULT_ENV:-}" != fsdp-med3d ]]; then
  echo 'Activate fsdp-med3d first.' >&2; exit 2
fi
LOG="$PROJECT_DIR/logs/sam_all_parts"
mkdir -p "$LOG"
if [[ -f "$LOG/latest.pid" ]] && kill -0 "$(cat "$LOG/latest.pid")" 2>/dev/null; then
  echo 'A 17-structure experiment is already active.' >&2; exit 2
fi
NAME="sam_all_parts_$(date -u +%Y%m%dT%H%M%SZ)_$$"
CACHE="${SAM_ALL_CACHE_DIR:-$PROJECT_DIR/outputs/private/sam_all_parts_cache_v1}"
RUN="$PROJECT_DIR/runs/$NAME"
SOURCE="${SAM_ALL_SOURCE_RUN:-$PROJECT_DIR/runs/sam_other_parts_20261127T084702Z_384068}"
AUDIT="${SAM_ALL_SOURCE_AUDIT:-$PROJECT_DIR/logs/sam_other_parts/sam_other_parts_20261127T084702Z_384068.audit.json}"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=2
export PYTHONFAULTHANDLER=1 MPLCONFIGDIR="$LOG/.mpl-cache"
mkdir -p "$MPLCONFIGDIR"
ln -sfn "$NAME.cache.log" "$LOG/latest.cache.log"
CUDA_VISIBLE_DEVICES="" python -u scripts/train_sam_all_parts.py prepare --source-run "$SOURCE" \
  --source-audit "$AUDIT" --cache-dir "$CACHE" --cpu-threads 2 2>&1 | tee "$LOG/$NAME.cache.log"
GPU_REQUEST="${GPU_ID:-auto}"
DEFAULT_EXCLUDES=0
if [[ "$GPU_REQUEST" == 0 ]]; then DEFAULT_EXCLUDES=""; fi
GPU_ARGS=(--gpu-id "$GPU_REQUEST" --exclude "${EXCLUDE_GPU_IDS-$DEFAULT_EXCLUDES}" \
  --output "$LOG/$NAME.gpu.json" --min-free-gib 48 --memory-budget-gib 24 --reserve-gib 16)
if [[ "${ALLOW_GPU_SHARING:-0}" == 1 ]]; then GPU_ARGS+=(--allow-sharing); fi
CUDA_VISIBLE_DEVICES="$(python scripts/fsdp_research_gpu.py "${GPU_ARGS[@]}")"
export CUDA_VISIBLE_DEVICES FSDP_RESEARCH_GPU_MEMORY_GIB=24
nohup python -u scripts/train_sam_all_parts.py train --source-run "$SOURCE" --source-audit "$AUDIT" \
  --cache-dir "$CACHE" --run-dir "$RUN" \
  --epochs "${SAM_ALL_EPOCHS:-30}" --patience "${SAM_ALL_PATIENCE:-10}" --eval-every 5 \
  --cpu-threads 2 --device cuda:0 > "$LOG/$NAME.log" 2>&1 < /dev/null &
PID=$!
printf '%s\n' "$PID" > "$LOG/$NAME.pid"
printf '%s\n' "$RUN" > "$LOG/latest_run.txt"
ln -sfn "$NAME.pid" "$LOG/latest.pid"
ln -sfn "$NAME.log" "$LOG/latest.log"
sleep 2
if ! kill -0 "$PID" 2>/dev/null; then wait "$PID" || { tail -n 60 "$LOG/$NAME.log"; exit 1; }; fi
echo "Experiment started PID=$PID; sequential FSDP-only control then joint17; no test reads."
echo "Log: $LOG/latest.log"
echo "Final comparison: $RUN/comparison.json"
