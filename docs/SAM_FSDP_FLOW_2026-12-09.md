# One-command FSDP audit and training workflow

The workflow finishes the checkpoint-quality audit, prepares training-only decisions, runs a bounded set of matched continuation studies, conditionally trains an eligible winner longer, and writes one comparison report. It uses the existing SAM-Med3D Turbo/history/CNN32 architecture and frozen physical cache. No source run, old checkpoint, preprocessing implementation or annotation is rewritten.

## Run on DGX

```bash
cd /home/D13K48009/raid/Clara/fsdp-train
conda activate fsdp-med3d
git pull --ff-only origin main
GPU_ID=auto EXCLUDE_GPU_IDS="" ALLOW_GPU_SHARING=1 \
  bash scripts/launch_sam_fsdp_flow.sh
```

The whole workflow runs in the background through one supervisor. Follow it with:

```bash
tail -n 50 -F logs/sam_fsdp_flow/latest.log
```

Inspect current stage/completion:

```bash
OUT="$(cat logs/sam_fsdp_flow/latest_output.txt)"
cat "$OUT/progress.json"
cat logs/sam_fsdp_flow/latest.process_exit.json
```

The exit record appears after the supervisor finishes. Ctrl+C exits `tail`; it does not stop the background workflow. Do not start a second standalone quality audit at the same time: that audit has its own writer lock.

## Stages

1. Reuse/finish validation premerge-mask verification and CT error overlays on CPU through the existing quality audit.
2. Select one eligible GPU, then reuse/finish quality inference on all 53 train patients for both original arms. No optimizer updates occur in either audit stage. Selection requires 48 GiB free and uses a 24 GiB PyTorch allocator cap plus 16 GiB headroom; sharing is explicit. No jobs are stopped and no device reservation is claimed.
3. Freeze a plan from joint17 **training** results only. Rank each FSDP side separately; the lowest-Dice quartile gets sampling weight 2 rather than 1. All 53 patients per side remain covered every epoch. The source is the best joint17 checkpoint because preserving the other 15 structures is part of the intended outcome. The higher-FSDP FSDP-only checkpoint remains an audit benchmark, not the warm start of these joint probes.
4. Run these short probes sequentially from the **same** joint17 weights and fresh optimizer:
   - `control`: original squared DiceCE detail loss, context weight 0.25, uniform extra FSDP sampling.
   - `hard_sampling`: only the extra FSDP sampling weights change. Every original FSDP view is still visited first.
   - `context01`: only the context-loss coefficient changes from 0.25 to 0.1.
   - `error_loss`: only the detail BCE weighting changes. Pooled train side-confusion counts determine its direction: if FP exceeds 1.25 times FN, background weight is 1.5; if FN exceeds 1.25 times FP, foreground weight is 1.5. Otherwise this arm would equal control and is explicitly skipped. The weighted BCE is normalized by the sum of voxel weights; Dice and context criterion remain unchanged. This modest rule is a hypothesis, not a proven solution.
5. Select an eligible probe by validation bilateral native FSDP Volume Dice. It must gain **more than 0.1 percentage points** over the source while other-structure macro Dice declines by **at most 2 percentage points**. These are prespecified workflow rules, not clinical acceptance criteria. If no candidate qualifies, keep the source and skip longer training.
6. Continue the eligible probe from its selected best weights for at most 24 additional epochs, using the same recipe and a fresh optimizer at half LR. Compare its best result with the probes under the same retention rule; a worse continuation cannot displace an eligible better probe.
7. Write the consolidated results, native validation predictions and three lowest-Dice validation CT/GT/prediction/error review figures for the selected checkpoint. Review figures are diagnostic native-index planes with maximum GT area and a 5 mm crop margin, not a complete all-slice review.

Probe default is **12 epochs per arm**, maximum **48 probe + 24 continuation = 72 new epochs**. Every stage evaluates at epoch 1, every third epoch and its final epoch; early stopping uses 6 epochs of patience and 0.001 minimum significant gain. The inherited epoch0 checkpoint remains eligible. No improvement can leave best epoch0 even after optimizer updates. Actual runtime depends on GPU, storage and early stopping; equal epoch caps do not guarantee equal completed updates.

All probes use the same per-epoch total view budget and equal FSDP/auxiliary exposure. Every annotated auxiliary view is visited once; the same total number of FSDP views is drawn with balanced right/left counts. Sampling changes case frequency within that fixed FSDP budget. This controls FSDP exposure **between the new probes**; it does not retroactively match the earlier FSDP-only/joint17 experiment or its optimizer state. LR remains SAM2e-6/CNN2e-5 for probes, fresh AdamW, accumulation4, gradient clipping1, BF16, existing light augmentation and partial encoder adaptation. Group losses, class counts, optimizer updates and clipping statistics are recorded.

## Outputs and manual continuation

Default workflow output is `runs/sam_fsdp_flow_v1`; its audit reuses the existing stable quality directory. The latest completed merge audit is read from `logs/sam_fsdp_merge_audit/latest_output.txt`.

- `request.json` and `plan.json`: budgets, immutable source/code hashes, train-only case ranking and loss rule.
- `arms/<name>/`: config, epoch history, latest resumable checkpoint, selected best checkpoint, summary and native `best_exports`.
- `comparison.csv`, `comparison.png`: source and measured candidate validation scores.
- `selected_val_patients.csv`, `selected_val_sides.csv`, `val_XX_review.png`: patient/side scores and the three lowest-Dice reviews.
- Root `summary.json`: selected directory/checkpoint, source/probe/continuation results, skipped-arm reasons, target status and provenance. Root completion is written only after final reporting succeeds.

If stopped or externally terminated, inspect the log/failure and rerun **the same launcher** manually. Audited patients are verified/reused; completed training arms are verified/skipped. An unfinished arm restores the last complete epoch's current/best model states, optimizer, RNG, early-stopping state and history; an interrupted epoch is replayed. Checkpoints use atomic replacement. The extra continuation begins from best weights with a **fresh** half-LR optimizer, whereas interruption recovery within that continuation restores its optimizer. No automatic retries or ignored SIGTERM are added. Old failure records can remain after recovery; use current progress, completed summary and latest process-exit record.

Override paths with `SAM_FLOW_OUTPUT_DIR`, `SAM_MERGE_AUDIT_DIR`, `SAM_QUALITY_SOURCE_RUN`, `SAM_ALL_CACHE_DIR`, `SAM_QUALITY_OUTPUT_DIR`. Override budgets before first launch with `SAM_FLOW_PROBE_EPOCHS` and `SAM_FLOW_CONTINUATION_EPOCHS`; set continuation to 0 to disable it. Budget/source/code changes require a new workflow directory and may require a separate quality cache contract. Retain existing runs. A GPU-selection failure preserves CPU work and stops; manually relaunch when capacity is available.

## Interpretation and verification

Primary score remains native bilateral patient-macro **Volume Dice**, threshold0.5, on 10 repeatedly inspected validation patients with GT-assisted class ROIs and five oracle points per present structure. Full native GT is scored, including any portions outside cached fields. Surface Dice1mm and right/left scores remain separate. This is not automatic whole-CT localization or independent test performance. The target flag refers to mean FSDP validation Volume Dice reaching 0.8; it does not guarantee every patient/side reaches 0.8. Test images/annotations are not read, and this workflow does not automatically evaluate the repeatedly selected model on test data.

The earlier 85.3890% test Dice concerns 15 non-FSDP structures. No new score or 80% FSDP achievement is established by adding this flow. Cases with incorrect annotations require review rather than automatic relabeling or exclusion.

Local verification passed 18 flow/quality/merge tests. New synthetic checks cover train-only ranking, side-balanced sampling/coverage/equal budget, intended BCE gradients and padding/context isolation, reactivation of CNN training parameters after the frozen audit loader, selection with the other-structure retention guard, a real CPU optimizer interrupted/resumed to exactly matching weights and history, changed-export rejection, sequential promotion, launcher forwarding and stopping after a child failure. Native review rendering was inspected using synthetic data. Python compilation and shell syntax checks passed. Actual SAM loading, MONAI loss integration and H100 training need execution in the original DGX environment.
