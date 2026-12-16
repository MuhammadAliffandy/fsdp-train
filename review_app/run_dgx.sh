#!/usr/bin/env bash
# Start the reviewer against completed output from the selected Joint17 checkpoint.
set -euo pipefail

app_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
project_dir="$(dirname "$app_dir")"
export JOINT17_DATA_DIR="${JOINT17_DATA_DIR:-$project_dir/outputs/private/joint17_cohort_v1/test}"
flow_summary="${JOINT17_FLOW_SUMMARY:-$project_dir/runs/sam_fsdp_flow_v1/summary.json}"

python - "$JOINT17_DATA_DIR" "$flow_summary" <<'PY'
import csv
import json
from pathlib import Path
import re
import sys

root, flow_path = map(Path, sys.argv[1:])
try:
    flow = json.loads(flow_path.read_text())
    summary = json.loads((root / "summary.json").read_text())
    checkpoint = flow["selected_checkpoint_sha256"]
    if not (flow["complete"] and re.fullmatch(r"[a-f0-9]{64}", checkpoint)
            and summary["complete"] and summary["split"] == "test"
            and summary["patient_count"] == 20 and summary["optimizer_updates"] == 0
            and summary["checkpoint_sha256"] == checkpoint):
        raise ValueError("The test report does not match the selected Joint17 checkpoint.")
    with (root / "patients.csv").open(newline="") as stream:
        ids = [row["original_ct_id"] for row in csv.DictReader(stream)]
    if len(ids) != 20 or len(set(ids)) != 20 or not all(re.fullmatch(r"[0-9]+", case) for case in ids):
        raise ValueError("The export must contain 20 unique CT case IDs.")
    if not (root / "case_classes.csv").is_file():
        raise ValueError("The per-structure score table is missing.")
    incomplete = []
    for case in ids:
        folder = root / case
        artifacts = [f"{case}_{name}.nii.gz" for name in ("CT", "GT", "Joint17_Prediction")]
        if not all((folder / filename).is_file() and (folder / filename).stat().st_size > 0
                   for filename in [*artifacts, "summary.json"]):
            incomplete.append(case)
            continue
        record = json.loads((folder / "summary.json").read_text())
        if not (record["complete"] and record["source_id"] == case
                and record["contract"]["checkpoint_sha256"] == checkpoint
                and set(artifacts) <= record["artifacts"].keys()):
            incomplete.append(case)
    if incomplete:
        raise ValueError("Missing or mismatched patient exports: " + ", ".join(incomplete))
except (OSError, KeyError, ValueError) as error:
    sys.exit(f"Joint17 viewer preflight failed: {error}")
print(f"Joint17 test verified: 20 cases, checkpoint {checkpoint[:12]}, data {root}", flush=True)
PY

cd "$app_dir"
exec python -m streamlit run streamlit_app.py     --server.address 127.0.0.1 --server.headless true --server.port "${JOINT17_PORT:-8501}"
