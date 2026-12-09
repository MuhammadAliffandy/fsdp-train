# FSDP layer-capacity continuation from the best completed flow

The previous flow selected hard sampling at printed FSDP validation Volume Dice46.00% and other-structure Dice85.02%. Its loss/context changes did not produce a large gain. The separate source quality audit measured roughly50–51% train Dice for older checkpoints, not this new best checkpoint. This workflow measures the actual current best's train fit and tests broader image-encoder adaptation and a small decoder change. It preserves all existing source/cache/training files and does not claim a layer is already proven defective.

## One-command launch on DGX

```bash
cd /home/D13K48009/raid/Clara/fsdp-train
conda activate fsdp-med3d
git pull --ff-only origin main
GPU_ID=auto EXCLUDE_GPU_IDS="" ALLOW_GPU_SHARING=1 \
  bash scripts/launch_sam_fsdp_capacity.sh
```

```bash
tail -n 50 -F logs/sam_fsdp_capacity/latest.log
```

The full pipeline runs in the background. Ctrl+C exits log viewing without stopping that job. Default source is the completed `runs/sam_fsdp_flow_v1`; output is a separate `runs/sam_fsdp_capacity_v1`. GPU selection checks48GiBfree and uses a32GiBPyTorch allocator cap plus16GiBheadroom. This is not a GPU reservation, and the cap does not include every CUDA/system allocation. No other jobs are stopped. A GPU failure, source mismatch, nonfinite update, OOM or external termination stops subsequent stages; no automatic retry or signal suppression is added.

## What runs

1. Verify the completed prior flow, its selected checkpoint/config/epoch/native exports, frozen original environment and cache. Use the selected best checkpoint rather than restarting from Turbo/random weights. A missing/inconsistent source stops before training.
2. Wrap the inherited model with two zero-initialized FSDP prior-gate parameters. At zero they produce exactly the inherited decode function. Reproduce its existing validation scores within the same1e-4tolerance used in prior training, then evaluate all53train and10val patients using the **same final17-map native protocol**. Cache native predictions and scoring records per patient so interrupted inference can continue.
3. Derive a hard-case sampling list exclusively from this current checkpoint's training side scores. Every RFSDP/LFSDP training view remains covered; bottom-quartile extra samples have weight2. Auxiliary exposure and total/FSDP view budget per completed epoch match across all new probes. No validation or test patient selects hard cases.
4. Run four separate probes, identically initialized from the current best:
   - `last2`: encoder blocks10/11, mask decoder and CNN train; control.
   - `last4`: encoder blocks8–11, mask decoder and CNN train.
   - `prior_gate`: same trainable backbone as last2, with trainable right/left prior gates.
   - `full_encoder`: all image-encoder parameters, including patch/position/neck components, plus mask decoder and CNN train. Prompt encoder remains frozen in every mode.
5. If eligible, continue the best probe from its own best weights for another bounded stage. Select again from source/probes/continuation, then evaluate the selected best on both full train and validation. Retain the original source if no candidate qualifies.
6. Produce comparison CSV/PNG, patient/side validation CSVs, native prediction exports, three lowest-Dice validation CT–GT–prediction/error reviews and a final summary. The selected stage's latest validation metrics are also reported when available, explicitly separate from best-checkpoint metrics. Latest-checkpoint train inference is not performed.

Probe default is18epochs each, maximum72probe epochs plus24continuation epochs. Early stopping patience9, significant-gain threshold0.001, evaluation at1/every3/final. The inherited epoch0checkpoint stays eligible. Probes use unchanged squared DiceCE, context coefficient0.25, original light augmentation, SAM/mask-decoder LR2e-6, CNN LR2e-5, accumulation4and gradient clipping1. Gate LR is1e-3for its two new scalar parameters only. Continuation starts with a fresh optimizer at half these rates; interruption recovery inside a stage restores its own optimizer/RNG/early-stop/current-best state at the last complete epoch. More trainable parameters increase compute/memory, so equal view/epoch budgets are not equal computational cost or guaranteed equal completed epochs.

## Decoder gate and measurements

The inherited decoder already has full/half-resolution CNN skips and32³fusion; it is not a purely coarse mask upsampler. For FSDP views only, the new output is:

`refined_new = refined_original + tanh(gate_for_side) * SAM_baseline`

Thus the effective baseline coefficient is `1+tanh(gate)`, within(0,2), initialized at1. The gate can reduce or increase dependence on the coarse SAM prior without discarding learned CNN weights. Other15class views bypass this change. This mode explicitly conditions the gate on the requested anatomy class ID already available to the class-ROI evaluator. It does not locate/classify that anatomy automatically. Dynamic oracle-click generation and its five-point budget remain unchanged; identical seeds do not imply identical click positions after predictions change.

`arms/<mode>/config.json` records every trainable parameter. `layer_updates.jsonl` samples optimizer update1and every25updates per epoch, reporting group gradient norm **after clipping**, active/total tensors, sampled actual weight delta and relative delta, and CUDA peak allocated memory. Up to1024elements per active tensor estimate weight changes; this is not an exact full-group relative update. The reused epoch history records global gradient norm **before clipping** and clipping frequency. Frozen groups are absent from optimizer logs by design; the trainability config distinguishes them from unexpectedly inactive trainable groups. An attempt ID separates traces from interrupted/replayed epochs. These diagnostics do not themselves prove a cause or determine model selection.

## Selection, outputs and continuation

An eligible candidate must gain more than0.1percentage points in validation bilateral FSDP Volume Dice while other-structure macro Dice drops by at most2percentage points relative to the current warm source. These are development rules, not clinical acceptance thresholds. The source is retained when no candidate qualifies. A continuation cannot displace a better eligible probe. `target_achieved` refers only to mean FSDP validation Volume Dice>=0.8, not every patient or side.

- `source.json`: frozen source/code/budget identities; `plan.json`: source evaluation checksum and train-only sampling.
- `source_eval/summary.json`: current warm checkpoint train and validation scores, with native cached exports.
- `arms/<mode>/`: latest/best checkpoints, config, history, parameter-update logs, validation exports and summary.
- `selected_eval/summary.json` when a candidate is selected, and root `selected_fit.json`: selected checkpoint train/validation scores. Do not substitute old source train scores.
- Root `summary.json`, `comparison.csv/png`, validation patient/side CSVs and review PNGs: final selection and its evidence.

Inspect `logs/sam_fsdp_capacity/latest.process_exit.json` and `$(cat logs/sam_fsdp_capacity/latest_output.txt)/progress.json`. On interruption, inspect the failure and manually rerun the same launcher. Completed arms/exports and saved patient inference records are verified/reused. An interrupted training epoch is replayed from its last complete epoch. Historical failure/optimizer-trace files can remain; final status comes from current progress, verified summary and latest process-exit record.

Overrides: `SAM_CAPACITY_SOURCE_FLOW`, `SAM_CAPACITY_OUTPUT_DIR`, `SAM_CAPACITY_PROBE_EPOCHS`, `SAM_CAPACITY_CONTINUATION_EPOCHS` before first launch. Source-flow must use the completed previous FSDP-flow schema. Set continuation0to disable it. Code/source/budget changes require a separate output directory. Existing experiments and fingerprinted runtime files are not edited.

These are exploratory, repeatedly inspected validation results with GT-assisted ROIs and5oracle points per GT-present class, threshold0.5, full native GT scoring and no test reads. They do not establish automatic segmentation, independent test performance, a theoretical architecture ceiling or an80%result. Actual trained-SAM/CUDA execution and any gain remain pending DGX execution. All24local capacity/flow/quality/merge tests passed. New synthetic checks cover exact inherited tensors/zero-gate identity, side-specific gate gradients, intended trainability, unchanged AdamW updates and serialized optimizer restoration, native evaluator equivalence to the original protocol, both-split patient inference continuation and altered-artifact rejection, selection/continuation/failure ordering and launcher forwarding. Python compilation and shell syntax checks passed.
