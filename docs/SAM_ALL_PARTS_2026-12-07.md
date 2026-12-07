# FSDP-focused continuation from the learned 15-structure SAM model

This experiment tests whether joint training with the other annotated structures improves RFSDP/LFSDP versus a FSDP-only continuation from exactly the same checkpoint. It is an assisted segmentation experiment with GT-centered class ROIs and five corrective oracle points per GT-present structure. It does not implement an automatic localizer or direct landmark-conditioned FSDP decoder. One shared SAMTurbo/history/CNN32 model performs binary prompted segmentation; class views share model weights, and logits are composed into one exclusive native17-class map.

## Source and data

The warm start is the validation-selected `model_best.pth` from `sam_other_parts_20261127T084702Z_384068`, checked against the source summary/config and training audit. The original Turbo implementation, foundation provenance and environment versions are checked through the existing frozen-input verifier. All source model keys load strictly, and both arms independently reload the same checkpoint. Old source files and existing evaluation/cache implementations remain unchanged.

Only the frozen53training patients and10validation patients are read from verified original17-class native caches. train_28remains excluded. Unexpected membership, a test row, duplicates or changed native hashes fail preparation. Both original RFSDP1andLFSDP9annotations are required. Test CT, labels, predictions and the recently inspected20-patient test cache are not loaded. The already inspected test split is not a fresh unseen holdout for future model claims.

The15existing class plans and context-derived53-patient normalization are inherited unchanged. Initial plans for labels1/9use training physical extents only: fixed96x160x208shape, at least0.25mminitial spacing, and a12mmextent margin. The roundtrip follow-up below qualifies grid phase and spacing using training GT only. Validation never changes those plans. Training views must retain all native target voxels and pass0.95roundtrip Dice; a failed gate stops rather than silently lowering the gate. Validation uses full native GT and reports partial input coverage. The native scoring patch must retain every annotated voxel.

### Training roundtrip follow-up

DGX preparation stopped at train_26/C01with retention1.0and roundtrip0.9150209455. This is native-label reconstruction fidelity after resampling, not model prediction Dice. Full physical retention alone does not guarantee faithful representation of label boundaries.

Before staging, `sam_all_parts_grid.py` now fits one frozen plan per FSDP class. It tries8origin phases at the initial spacing, then0.8and0.6spacing factors if required (maximum24candidates). Tensor dimensions remain96x160x208; finer spacing changes the physical field and does not create new acquired CT detail. A smaller field is accepted only if every training case still has full target retention and roundtrip>=0.95. Validation/test do not select phase, spacing or candidate order. Other15plans and normalization remain unchanged. Both arms reuse the same selected plans.

The label-only geometry probe is tested against the existing `physical.make_sample` retention/roundtrip calculations. Probes avoid CT normalization and SAM context generation during candidate search. Each candidate stops at its first failing training case, which is prioritized in the next trial to reduce repeated work. Reports are saved incrementally to `grid_planning.json`; fully qualified FSDP plans are saved in `fsdp_grid_plans.json` with source/code identity. Partial view staging must be regenerated after a grid/code change. Original native files remain unchanged. If no bounded candidate meets the original gates, preparation stops and retains diagnostics; successful fitting on the actual DGX cohort is not claimed before it runs.

CPU audit and class staging finish before GPU selection. A reusable private cache is stored under `outputs/private/sam_all_parts_cache_v1`, with a source/code contract and class file checksums. A failed or incompatible completed cache is not silently reinterpreted. Partial preparation can be rerun but currently rebuilds staging; training does not resume optimizer state automatically. Disk writes retain a12GiBfloor. Cache completion and sufficient space must be confirmed on DGX.

## Arms and metrics

The launcher runs `fsdp_only`, then `joint17` sequentially on one GPU. Each arm has at most30additional epochs, constant SAM LR2e-6/CNN LR2e-5, fresh AdamW, accumulation4, gradient clipping1and the previous light train augmentation. Encoder blocks10/11, mask decoder and CNN refiner are trainable; the earlier encoder/prompt modules remain frozen as in the successful partial-encoder recipe. Every continuation starts from the original15-structure checkpoint, never the preceding arm's result.

Joint epochs visit every other-structure training view once and sample the same number of FSDP views, approximately equally across right/left and cycling across patients. The control uses only FSDP views for the same total ROI steps and optimizer updates per completed epoch. Thus this matches total update budget, not FSDP-specific exposure: joint50%FSDP versus control100%FSDP. Per-class sampling counts are logged. Different early-stop epochs can yield different total compute.

Both arms are evaluated identically using all17GT-present class views and the final mutually exclusive native map. Primary selection is mean patient bilateral FSDP Volume Dice, using the union of IDs1/9for each of the10validation patients. Right/left class Dice, FSDP Surface Dice1mm, other15Volume Dice and overall17-class Volume Dice are reported separately. The overall average never selects the checkpoint. Epoch0is evaluated and eligible for selection. Validation runs at epoch1, every5epochs and the budget endpoint. Early stopping uses a10epoch patience window and0.001minimum improvement; weights are saved for any best primary score. The selected checkpoint is re-evaluated and its primary score must reproduce before completion.

Absent classes are not localized or scored. Fixed threshold0.5and the same five-point rule/seeds apply in both arms. Test-derived thresholds or ROI enlargement are not used. The historical FSDP~50%benchmark has different preprocessing/initialization and remains contextual; the new matched control is the proper comparison for the joint-training hypothesis. Target80%FSDP Volume Dice is a goal, not an expected or established outcome.

## DGX command

With `fsdp-med3d` active:

```bash
git pull --ff-only origin main
GPU_ID=0 EXCLUDE_GPU_IDS="" ALLOW_GPU_SHARING=1 \
bash scripts/launch_sam_all_parts_nohup.sh
```

PhysicalGPU0is explicit here and sharing is opt-in. GPU selection still requires48GiBfree, keeps16GiBheadroom relative to a24GiBPyTorch allocator cap, and stops no other jobs. These are launch-time checks, not a reservation or a cap on all CUDA library/context memory. CPU preparation stays in the foreground; keep that terminal connected until the GPU experiment has launched. `GPU_ID=auto` requests another eligible GPU, withGPU0excluded by default. A root-issued stop is honored and is not retried or disguised.

Optional environment variables: `SAM_ALL_SOURCE_RUN`, `SAM_ALL_SOURCE_AUDIT`, `SAM_ALL_CACHE_DIR`, `SAM_ALL_EPOCHS` and `SAM_ALL_PATIENCE`. Changed code/source requires a separate cache contract/directory.

```bash
tail -n 60 -F logs/sam_all_parts/latest.log
cat "$(cat logs/sam_all_parts/latest_run.txt)/joint17/progress.json"
cat "$(cat logs/sam_all_parts/latest_run.txt)/comparison.json"
```

The joint progress file appears only after the first arm finishes and joint training begins. `comparison.json` exists only after both arms finish successfully. Each arm retains `initial_metrics.json`, `history.json`, `progress.json`, `model_best.pth`, `summary.json` and native validation prediction exports. The root `failure.json` records caught failures; SIGTERM can end the process before that file is written. No complete results, actual GPU run or new test score are claimed by this implementation step.
