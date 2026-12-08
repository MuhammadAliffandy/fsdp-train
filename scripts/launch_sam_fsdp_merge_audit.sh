#!/usr/bin/env bash
set -euo pipefail
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"
if [[ "${CONDA_DEFAULT_ENV:-}" != fsdp-med3d ]]; then
  echo 'Activate fsdp-med3d first.' >&2; exit 2
fi
LOG="$PROJECT_DIR/logs/sam_fsdp_merge_audit"
mkdir -p "$LOG/.mpl-cache"
if [[ -f "$LOG/latest.pid" ]] && kill -0 "$(cat "$LOG/latest.pid")" 2>/dev/null; then
  echo 'A merge audit is already active.' >&2; exit 2
fi
NAME="sam_fsdp_merge_audit_$(date -u +%Y%m%dT%H%M%SZ)_$$"
RUN="${SAM_MERGE_SOURCE_RUN:-$PROJECT_DIR/runs/sam_all_parts_20261207T125308Z_826462}"
CACHE="${SAM_ALL_CACHE_DIR:-$PROJECT_DIR/outputs/private/sam_all_parts_cache_v1}"
OUTPUT="$PROJECT_DIR/outputs/private/$NAME"
GPU_REQUEST="${GPU_ID:-auto}"
DEFAULT_EXCLUDES=0
if [[ "$GPU_REQUEST" == 0 ]]; then DEFAULT_EXCLUDES=""; fi
GPU_ARGS=(--gpu-id "$GPU_REQUEST" --exclude "${EXCLUDE_GPU_IDS-$DEFAULT_EXCLUDES}" \
  --output "$LOG/$NAME.gpu.json" --min-free-gib 48 --memory-budget-gib 24 --reserve-gib 16)
if [[ "${ALLOW_GPU_SHARING:-0}" == 1 ]]; then GPU_ARGS+=(--allow-sharing); fi
CUDA_VISIBLE_DEVICES="$(python scripts/fsdp_research_gpu.py "${GPU_ARGS[@]}")"
export CUDA_VISIBLE_DEVICES FSDP_RESEARCH_GPU_MEMORY_GIB=24
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=2
export MPLCONFIGDIR="$LOG/.mpl-cache" PYTHONFAULTHANDLER=1
EXTRA_ARGS=()
if [[ "${SAM_MERGE_FULL_REPLAY:-0}" == 1 ]]; then EXTRA_ARGS+=(--full-replay); fi
# Keep an element on Bash3, where expanding an empty array under nounset fails.
EXTRA_ARGS+=(--device cuda:0)
if [[ -n "${SAM_MERGE_RESUME_FROM:-}" ]]; then
  EXTRA_ARGS+=(--resume-from "$SAM_MERGE_RESUME_FROM")
fi
nohup python -u scripts/watch_sam_parts_test_process.py --record-prefix "$LOG/$NAME" -- \
  python -u scripts/audit_sam_fsdp_merge.py --run-dir "$RUN" --cache-dir "$CACHE" \
  --output "$OUTPUT" "${EXTRA_ARGS[@]}" > "$LOG/$NAME.log" 2>&1 < /dev/null &
PID=$!
printf '%s\n' "$PID" > "$LOG/$NAME.pid"
printf '%s\n' "$OUTPUT" > "$LOG/latest_output.txt"
ln -sfn "$NAME.pid" "$LOG/latest.pid"
ln -sfn "$NAME.log" "$LOG/latest.log"
ln -sfn "$NAME.process_exit.json" "$LOG/latest.process_exit.json"
sleep 2
if ! kill -0 "$PID" 2>/dev/null; then wait "$PID" || { tail -n 60 "$LOG/$NAME.log"; exit 1; }; fi
echo "Frozen merge audit started PID=$PID; zero optimizer updates; validation only."
echo "Log: $LOG/latest.log"
echo "Summary: $OUTPUT/summary.json"
