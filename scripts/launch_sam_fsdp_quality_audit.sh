#!/usr/bin/env bash
set -euo pipefail
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"
if [[ "${CONDA_DEFAULT_ENV:-}" != fsdp-med3d ]]; then
  echo 'Activate fsdp-med3d first.' >&2; exit 2
fi
LOG="$PROJECT_DIR/logs/sam_fsdp_quality"
mkdir -p "$LOG/.mpl-cache"
if [[ -f "$LOG/latest.pid" ]] && kill -0 "$(cat "$LOG/latest.pid")" 2>/dev/null; then
  echo 'A quality audit is already active.' >&2; exit 2
fi
NAME="sam_fsdp_quality_$(date -u +%Y%m%dT%H%M%SZ)_$$"
RUN="${SAM_QUALITY_SOURCE_RUN:-$PROJECT_DIR/runs/sam_all_parts_20261207T125308Z_826462}"
CACHE="${SAM_ALL_CACHE_DIR:-$PROJECT_DIR/outputs/private/sam_all_parts_cache_v1}"
MERGE="${SAM_MERGE_AUDIT_DIR:-}"
if [[ -z "$MERGE" ]]; then
  POINTER="$PROJECT_DIR/logs/sam_fsdp_merge_audit/latest_output.txt"
  if [[ ! -f "$POINTER" ]]; then echo 'Set SAM_MERGE_AUDIT_DIR to the completed merge audit.' >&2; exit 2; fi
  MERGE="$(cat "$POINTER")"
fi
OUTPUT="${SAM_QUALITY_OUTPUT_DIR:-$PROJECT_DIR/outputs/private/sam_fsdp_quality_$(basename "$RUN")_v1}"
ARGS=(--run-dir "$RUN" --cache-dir "$CACHE" --merge-dir "$MERGE" --output "$OUTPUT" --resume)
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=2
export MPLCONFIGDIR="$LOG/.mpl-cache" PYTHONFAULTHANDLER=1
printf '%s\n' "$OUTPUT" > "$LOG/latest_output.txt"
ln -sfn "$NAME.validation.log" "$LOG/latest.validation.log"
ln -sfn "$NAME.validation.log" "$LOG/latest.log"
echo 'Building validation metrics and worst-case CT overlays on CPU first.'
CUDA_VISIBLE_DEVICES="" python -u scripts/audit_sam_fsdp_quality.py --phase validation "${ARGS[@]}" \
  2>&1 | tee "$LOG/$NAME.validation.log"
if python -c 'import json,sys; from pathlib import Path; p=Path(sys.argv[1]); sys.exit(0 if p.is_file() and json.loads(p.read_text()).get("complete") else 1)' "$OUTPUT/summary.json"; then
  echo "Quality audit already complete: $OUTPUT/summary.json"; exit 0
fi
GPU_REQUEST="${GPU_ID:-auto}"
DEFAULT_EXCLUDES=0
if [[ "$GPU_REQUEST" == 0 ]]; then DEFAULT_EXCLUDES=""; fi
GPU_ARGS=(--gpu-id "$GPU_REQUEST" --exclude "${EXCLUDE_GPU_IDS-$DEFAULT_EXCLUDES}" \
  --output "$LOG/$NAME.gpu.json" --min-free-gib 48 --memory-budget-gib 24 --reserve-gib 16)
if [[ "${ALLOW_GPU_SHARING:-0}" == 1 ]]; then GPU_ARGS+=(--allow-sharing); fi
if ! CUDA_VISIBLE_DEVICES="$(python scripts/fsdp_research_gpu.py "${GPU_ARGS[@]}")"; then
  echo "Validation report retained: $OUTPUT/partial_summary.json"
  echo 'No training-set inference started. Rerun this launcher when a GPU is available.'
  exit 2
fi
export CUDA_VISIBLE_DEVICES FSDP_RESEARCH_GPU_MEMORY_GIB=24
nohup python -u scripts/watch_sam_parts_test_process.py --record-prefix "$LOG/$NAME" -- \
  python -u scripts/audit_sam_fsdp_quality.py --phase train --device cuda:0 "${ARGS[@]}" \
  > "$LOG/$NAME.log" 2>&1 < /dev/null &
PID=$!
printf '%s\n' "$PID" > "$LOG/$NAME.pid"
ln -sfn "$NAME.pid" "$LOG/latest.pid"
ln -sfn "$NAME.log" "$LOG/latest.log"
ln -sfn "$NAME.process_exit.json" "$LOG/latest.process_exit.json"
sleep 2
if ! kill -0 "$PID" 2>/dev/null; then wait "$PID" || { tail -n 60 "$LOG/$NAME.log"; exit 1; }; fi
echo "Frozen train-set inference started PID=$PID; zero optimizer updates; no test images."
echo "Log: $LOG/latest.log"
echo "Report: $OUTPUT/summary.json"
echo 'Completed patients are verified and reused on a manual rerun.'
