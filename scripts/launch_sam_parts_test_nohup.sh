#!/usr/bin/env bash
set -euo pipefail
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"
if [[ "${CONDA_DEFAULT_ENV:-}" != fsdp-med3d ]]; then
  echo 'Activate fsdp-med3d first.' >&2; exit 2
fi
SOURCE="${FSDP_SOURCE_ROOT:-$HOME/raid/normal case_86}"
if [[ ! -d "$SOURCE/labelsTr" || ! -d "$SOURCE/ColorTable" ]]; then
  echo "Expected original labelsTr and ColorTable under: $SOURCE" >&2; exit 2
fi
LOG="$PROJECT_DIR/logs/sam_parts_test"
mkdir -p "$LOG"
if [[ -f "$LOG/latest.pid" ]] && kill -0 "$(cat "$LOG/latest.pid")" 2>/dev/null; then
  echo 'A SAM test evaluation is already active.' >&2; exit 2
fi
NAME="sam_parts_test_$(date -u +%Y%m%dT%H%M%SZ)_$$"
GPU_MEMORY_GIB="${SAM_TEST_GPU_MEMORY_GIB:-24}"
if [[ ! "$GPU_MEMORY_GIB" =~ ^[1-9][0-9]*$ ]] || (( GPU_MEMORY_GIB > 24 )); then
  echo 'SAM_TEST_GPU_MEMORY_GIB must be an integer from 1 to 24.' >&2; exit 2
fi
THREADS="${SAM_TEST_CPU_THREADS:-4}"
if [[ ! "$THREADS" =~ ^[0-9]+$ ]] || (( THREADS < 1 || THREADS > 64 )); then
  echo 'SAM_TEST_CPU_THREADS must be an integer from 1 to 64.' >&2; exit 2
fi
EVALUATION_ARGS=(--cpu-threads "$THREADS")
CACHE_POLICY_ARGS=(--resume)
CACHE_NAME=sam_parts_test_cache_v2
if [[ "${SAM_TEST_ALLOW_PARTIAL_FOV:-0}" == 1 ]]; then
  CACHE_POLICY_ARGS+=(--allow-partial-fov)
  EVALUATION_ARGS+=(--allow-partial-fov)
  CACHE_NAME=sam_parts_test_cache_v2_full_target
fi
if [[ "${SAM_TEST_STAGED_LOAD:-0}" == 1 ]]; then
  EVALUATION_ARGS+=(--staged-load --transfer-pause-seconds "${SAM_TEST_TRANSFER_PAUSE_SECONDS:-0.1}"
    --class-pause-seconds "${SAM_TEST_CLASS_PAUSE_SECONDS:-1}")
fi
if [[ "${SAM_TEST_RELEASE_CACHE:-0}" == 1 ]]; then EVALUATION_ARGS+=(--release-cache); fi
export FSDP_RESEARCH_GPU_MEMORY_GIB="$GPU_MEMORY_GIB" OMP_NUM_THREADS="$THREADS" MKL_NUM_THREADS="$THREADS" OPENBLAS_NUM_THREADS="$THREADS"
export ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS="$THREADS" PYTHONFAULTHANDLER=1
export MPLCONFIGDIR="$LOG/.mpl-cache"
mkdir -p "$MPLCONFIGDIR"
if [[ "${SAM_TEST_USE_CACHE:-0}" == 1 ]]; then
  CACHE="${SAM_TEST_CACHE_DIR:-$PROJECT_DIR/outputs/private/$CACHE_NAME}"
  ln -sfn "$NAME.cache.log" "$LOG/latest.cache.log"
  echo "Preparing/verifying CPU test cache before selecting a GPU: $CACHE"
  CUDA_VISIBLE_DEVICES="" python -u scripts/prepare_sam_parts_test_cache.py \
    --source-root "$SOURCE" --output "$CACHE" --cpu-threads "$THREADS" "${CACHE_POLICY_ARGS[@]}" \
    2>&1 | tee "$LOG/$NAME.cache.log"
  EVALUATION_ARGS+=(--cache-dir "$CACHE")
fi
GPU_REQUEST="${GPU_ID:-auto}"
DEFAULT_EXCLUDES=0
if [[ "$GPU_REQUEST" == 0 ]]; then DEFAULT_EXCLUDES=""; fi
GPU_EXCLUDES="${EXCLUDE_GPU_IDS-$DEFAULT_EXCLUDES}"
echo "GPU request=$GPU_REQUEST; excluded=[$GPU_EXCLUDES]"
GPU_ARGS=(--gpu-id "$GPU_REQUEST" --output "$LOG/$NAME.gpu.json"
  --min-free-gib 48 --exclude "$GPU_EXCLUDES" --memory-budget-gib "$GPU_MEMORY_GIB" --reserve-gib 16)
if [[ "${ALLOW_GPU_SHARING:-0}" == 1 ]]; then GPU_ARGS+=(--allow-sharing); fi
CUDA_VISIBLE_DEVICES="$(python scripts/fsdp_research_gpu.py "${GPU_ARGS[@]}")"
export CUDA_VISIBLE_DEVICES
OUTPUT="$PROJECT_DIR/outputs/private/$NAME"
nohup python -u scripts/watch_sam_parts_test_process.py --record-prefix "$LOG/$NAME" -- \
  python -u scripts/run_sam_parts_test_observed.py --signal-report "$LOG/$NAME.signal.json" -- \
  --source-root "$SOURCE" \
  --output "$OUTPUT" --device cuda:0 "${EVALUATION_ARGS[@]}" > "$LOG/$NAME.log" 2>&1 < /dev/null &
PID=$!
printf '%s\n' "$PID" > "$LOG/$NAME.pid"
printf '%s\n' "$OUTPUT" > "$LOG/latest_output.txt"
ln -sfn "$NAME.pid" "$LOG/latest.pid"
ln -sfn "$NAME.log" "$LOG/latest.log"
ln -sfn "$NAME.child.json" "$LOG/latest.child.json"
ln -sfn "$NAME.process_exit.json" "$LOG/latest.process_exit.json"
ln -sfn "$NAME.signal.json" "$LOG/latest.signal.json"
ln -sfn "$NAME.signal_setup.json" "$LOG/latest.signal_setup.json"
sleep 2
if ! kill -0 "$PID" 2>/dev/null; then
  wait "$PID" || { tail -n 60 "$LOG/$NAME.log"; exit 1; }
fi
echo "Assisted test evaluation started: PID=$PID; no training; all20test patients."
echo "Output: $OUTPUT"
echo "Log: $LOG/latest.log"
