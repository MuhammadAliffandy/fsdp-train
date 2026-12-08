# Frozen FSDP train/validation quality audit

The completed merge audit shows that FSDP is already weak before merging: bilateral validation Volume Dice is 46.0996% for FSDP-only and 43.6204% for joint17. The merge changes those scores by only +0.04293 and +0.27121 percentage points. This next diagnostic measures learning on the training cohort and the kinds of errors in each split before prescribing another training recipe.

## Protocol and outputs

- Use each arm's existing validation-selected best checkpoint. No optimizer, augmentation, threshold search or retraining.
- Score all 53 usable training patients and all 10 validation patients for both arms. Exclude train_28 and every test image/annotation/cache.
- Compare native full-GT FSDP masks **before** merging with the other 15 structures. Retain the fixed GT-assisted ROI, five oracle points per side, threshold 0.5 and deterministic seeds from the merge audit. This remains assisted segmentation.
- Reuse the completed validation premerge masks on CPU, verify their geometry and hashes, and reproduce the recorded TP/FP/FN and Dice. Training masks require new frozen-checkpoint CUDA/BF16 inference with the same input views.
- Record bilateral patient-macro Volume Dice, per-side Dice, precision, recall, TP/FP/FN, empty predictions and predicted/GT volume ratio. Physical volumes use each patient's native voxel spacing. Report pooled micro Dice separately; do not mix it with patient-macro Dice.
- Save native masks and patient JSON after each completed case. On a manual rerun, verify the checkpoint/cache contract, native source hash, mask hash/geometry and recomputed metrics before reusing a case. No automatic retries or ignored termination signals.

Each arm produces `train_patients.csv`, `val_patients.csv`, per-side CSVs, per-patient JSON/native FSDP masks, and figures for the three lowest-Dice patients per split. Each figure shows the same native CT planes with GT, prediction and errors, preserving pixel spacing. Plane selection uses maximum GT area on each native index axis; this is a diagnostic selection, not a full-volume visual review. Display CT intensities use [-1200,1200]; numerical input pixels are not changed. Error colors distinguish false positives, false negatives and wrong-side assignments. A bilateral union can conceal a side error, so inspect side scores too.

The root `partial_summary.json` is available after CPU validation. `summary.json` is written only when both arms have all 53 train and 10 validation results. Each split reports its measured and expected patient counts. A train-minus-validation Dice difference is reported only for complete splits. `contract.json`, `progress.json` and any `failure.json` retain provenance/status; an old failure record can remain after a successful manual continuation, so use the current progress/summary and process-exit record for final status.

## Run manually on DGX

```bash
cd "$HOME/raid/Clara/fsdp-train"
conda activate fsdp-med3d
git pull --ff-only origin main
GPU_ID=auto EXCLUDE_GPU_IDS="" ALLOW_GPU_SHARING=1 \
  bash scripts/launch_sam_fsdp_quality_audit.sh
```

The launcher takes the completed merge directory from `logs/sam_fsdp_merge_audit/latest_output.txt`. To select another completed merge audit, set `SAM_MERGE_AUDIT_DIR` explicitly. Default source run is `runs/sam_all_parts_20261207T125308Z_826462`, default cache is `outputs/private/sam_all_parts_cache_v1`, and the stable output is `outputs/private/sam_fsdp_quality_sam_all_parts_20261207T125308Z_826462_v1`. Overrides are `SAM_QUALITY_SOURCE_RUN`, `SAM_ALL_CACHE_DIR` and `SAM_QUALITY_OUTPUT_DIR`.

CPU validation runs first in the foreground; no GPU is requested until it succeeds. If GPU selection fails, the validation outputs remain available. Rerun the same launcher manually when capacity is available. GPU selection uses at least 48 GiB free, a 24 GiB PyTorch allocator budget and 16 GiB headroom. These are checks/caps, not a device reservation or a guaranteed cure for external SIGTERM. Explicit `GPU_ID=0` defaults to an empty exclusion list; sharing requires the explicit setting above. No other processes are stopped.

```bash
# CPU validation phase
tail -n 40 -f logs/sam_fsdp_quality/latest.validation.log

# Background training-set inference, after GPU selection succeeds
tail -n 40 -f logs/sam_fsdp_quality/latest.log

# Completion or interruption of that background process
cat logs/sam_fsdp_quality/latest.process_exit.json
cat "$(cat logs/sam_fsdp_quality/latest_output.txt)/progress.json"
```

`latest.log` first points to the new CPU log, then switches to the GPU log when background inference starts. Use `tail -F` to follow that switch. The process-exit pointer identifies the most recently launched GPU phase and can be older if the current attempt stops at CPU validation/GPU selection. A completed GPU phase needs returncode 0 and a complete root summary. Restarting the launcher verifies saved patients; it does not restart training.

## Interpretation limits

A large train/validation gap would support investigating generalization. Low scores on both would support investigating representation, optimization and input/annotation consistency. Neither pattern alone identifies a unique cause. Low precision with high recall and an excessive volume ratio suggests extra predicted area; low recall suggests missed target. Inspect the overlays and side-specific counts before changing loss weights or sampling. Ratios near one can still accompany poor spatial overlap.

Validation selected the checkpoints and has been inspected repeatedly. These diagnostics are not new independent test results, and the earlier 85.3890% test Dice concerns the other 15 structures. No 80% FSDP claim follows from this implementation.

## Local verification

Synthetic tests cover physical-volume/count calculations, empty predictions, wrong-side errors, macro versus micro Dice, CPU-only validation reproduction, a simulated interruption followed by continuation through all 126 arm/patient results, rejection of altered saved metrics, unchanged source merge artifacts, and launcher failure boundaries/GPU0 sharing arguments. The renderer was inspected on synthetic data. GPU inference/model loading are mocked in local integration checks; actual checkpoint execution and measured train/validation findings require DGX.
