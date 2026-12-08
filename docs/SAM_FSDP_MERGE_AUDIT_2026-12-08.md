# Frozen-checkpoint FSDP merge audit

Purpose: determine how the final exclusive17-class merge changes FSDP predictions for the completed FSDP-only and joint17arms of `sam_all_parts_20261207T125308Z_826462`. No retraining, optimizer updates, threshold search or test image access occurs. This is a validation diagnostic, not a new test result or a promoted model.

The same saved best checkpoints, CPU class views, normalization/grids, BF16autocast and five corrective oracle points are used. The code verifies source/cached-helper hashes, warm-start provenance, arm config/epoch/checkpoint hashes and cache checksum. Source trainer/preprocessing files are not edited, so completed caches remain usable.

Default execution replays only class1and9for all10validation patients per arm. It reuses each arm's existing `best_exports/val_XX_prediction17.nii.gz`, checks native geometry, and requires exact reproduction of the recorded per-patient FSDP and per-class TP/FP/FN counts before attribution. Export hashes are recorded. Saved final FSDP must be a subset of replayed positive FSDP; a mismatch stops diagnosis rather than attributing numerical/provenance differences to merge competition. `SAM_MERGE_FULL_REPLAY=1` explicitly replays all17present classes instead if a full recomputation is needed. Full replay still requires reproduction of recorded final confusion counts.

Before-merge bilateral FSDP is the union of positive logits from RFSDP/LFSDP at threshold0.5. Right/left competition uses the same strict greater-than rule and class ordering as training validation. Per-side metrics distinguish independent binary masks, the exclusive two-FSDP map, and final17map. The report includes overlap between the two raw FSDP masks. No class-specific threshold or GT-selected winner is introduced.

Outputs separate true FSDP voxels displaced to other classes from FSDP false positives removed by other classes. A merge can remove both, so a true-positive loss does not alone prove that net Dice declined. `delta_after_minus_before` is computed from mean patient bilateral native Dice over the same10patients. Counts of displaced voxels are summed and remain separate from patient-macro Dice. Competitor class IDs/names are reported in per-case conflict rows.

## DGX command

### Continue from an interrupted audit

`SAM_MERGE_RESUME_FROM` points to a prior audit output. A new output folder/log is created; old files are never overwritten. Completed patient JSON and all four native masks must exist. Native geometry/GT, before/after metrics, final-map pixels against the frozen source export, source-export checksum, displacement counts and competitor/per-side exclusive metrics are checked. New records additionally bind checkpoint and artifact checksums. Incomplete cases are recomputed; inconsistent completed records stop rather than being silently accepted. Models are loaded lazily only when an arm has an unfinished patient.

```bash
merge_previous_output=$(cat logs/sam_fsdp_merge_audit/latest_output.txt)
GPU_ID=auto EXCLUDE_GPU_IDS="" ALLOW_GPU_SHARING=1 \
SAM_MERGE_RESUME_FROM="$merge_previous_output" \
bash scripts/launch_sam_fsdp_merge_audit.sh
```

The pointer must be captured before launching, because the new launcher updates it. Logs show `verified saved result reused; no inference`. Independent binary-side metrics in old records lack saved raw-side masks, so they are retained as prior-run values and marked `resumed_legacy_side_metrics`; bilateral and exclusive-side metrics are verified from saved native masks. A full-replay request does not reuse old two-class replay records. Reuse requires the original exported17-class predictions to remain available. New patient records are committed after all native masks are written, with artifact checksums. No automatic restart, signal suppression or changed inference recipe is introduced. A recurring external stop still requires checking the server's permitted execution/allocation rules.

With `fsdp-med3d` active, from the project directory:

```bash
git pull --ff-only origin main
GPU_ID=0 EXCLUDE_GPU_IDS="" ALLOW_GPU_SHARING=1 \
bash scripts/launch_sam_fsdp_merge_audit.sh
tail -n 60 -F logs/sam_fsdp_merge_audit/latest.log
```

`SAM_MERGE_SOURCE_RUN` and `SAM_ALL_CACHE_DIR` override the source experiment/cache. The original source training audit/manifest defaults remain in the Python CLI for explicit custom invocation. GPU selection retains the48GiBfree check,24GiBPyTorch allocator cap and16GiBheadroom; sharing is explicit and is not a reservation. The supervisor records exit status, honors signals and does not retry. One arm's model is released before loading the other. Minimum output free space is4GiBat startup and2GiBbetween patient writes.

The unique private output folder is recorded in `logs/sam_fsdp_merge_audit/latest_output.txt`. Each arm gets patient JSON, `patients.csv`, `conflicts.csv` when any conflicts occur, `summary.json` and native masks for FSDP-before, final17after, FSDPGT and true-FSDP voxels lost to other classes. Root `summary.json` is complete only after both10-patient arms pass provenance/reproduction checks. Partial output and `failure.json` are retained on caught failure.

```bash
python - <<'PY'
import json
from pathlib import Path
out = Path(Path('logs/sam_fsdp_merge_audit/latest_output.txt').read_text().strip())
r = json.loads((out/'summary.json').read_text())
for arm, s in r['results'].items():
    print(arm, 'before:', f"{s['before_volume_dice']:.2%}",
          'after:', f"{s['after_volume_dice']:.2%}",
          'true FSDP lost:', s['true_fsdp_voxels_lost'],
          'false positives removed:', s['false_fsdp_voxels_removed'])
PY
```

Interpretation: low premerge Dice points to a deficit already present in the prompted FSDP outputs; a substantial additional drop after merging quantifies a merge contribution, without proving the remaining cause. A better premerge result is not automatically a deployable17-class prediction because its masks can overlap other structures. No further model/threshold changes follow automatically from this diagnostic. Actual checkpoint execution and patient findings require DGX.
