#!/usr/bin/env bash
set -euo pipefail
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"
if [[ "${CONDA_DEFAULT_ENV:-}" != fsdp-med3d ]]; then echo 'Activate fsdp-med3d first.' >&2; exit 2; fi
LOG="$PROJECT_DIR/logs/sam_fsdp_capacity"
mkdir -p "$LOG/.mpl-cache"
if [[ -f "$LOG/latest.pid" ]] && kill -0 "$(cat "$LOG/latest.pid")" 2>/dev/null; then
  echo 'A capacity flow is already active.' >&2; exit 2
fi
NAME="sam_fsdp_capacity_$(date -u +%Y%m%dT%H%M%SZ)_$$"
OUTPUT="${SAM_CAPACITY_OUTPUT_DIR:-$PROJECT_DIR/runs/sam_fsdp_capacity_v1}"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=2
export MPLCONFIGDIR="$LOG/.mpl-cache" PYTHONFAULTHANDLER=1
nohup python -u scripts/watch_sam_parts_test_process.py --record-prefix "$LOG/$NAME" -- \
  python -u scripts/run_sam_fsdp_capacity.py --output "$OUTPUT" \
  --source-flow "${SAM_CAPACITY_SOURCE_FLOW:-$PROJECT_DIR/runs/sam_fsdp_flow_v1}" \
  --probe-epochs "${SAM_CAPACITY_PROBE_EPOCHS:-18}" --continuation-epochs "${SAM_CAPACITY_CONTINUATION_EPOCHS:-24}" \
  > "$LOG/$NAME.log" 2>&1 < /dev/null &
PID=$!
printf '%s\n' "$PID" > "$LOG/$NAME.pid"
printf '%s\n' "$OUTPUT" > "$LOG/latest_output.txt"
ln -sfn "$NAME.pid" "$LOG/latest.pid"
ln -sfn "$NAME.log" "$LOG/latest.log"
ln -sfn "$NAME.process_exit.json" "$LOG/latest.process_exit.json"
sleep 2
if ! kill -0 "$PID" 2>/dev/null; then wait "$PID" || { tail -n 60 "$LOG/$NAME.log"; exit 1; }; fi
echo "FSDP layer-capacity flow started PID=$PID"
echo "Log: $LOG/latest.log"
echo "Final report: $OUTPUT/summary.json"
echo 'Best-checkpoint train/val audit -> layer/gate probes -> eligible continuation -> selected train/val and report.'
