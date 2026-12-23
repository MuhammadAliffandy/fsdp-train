# Joint17 benchmark against four 3D models

Compare Joint17 with 3D U-Net, nnU-Net v2 3D full-resolution, MedNeXt,
and Swin UNETR on the same 20 held-out patients. Report bilateral FSDP
and the 15 non-FSDP structures separately. The completed DGX benchmark
is documented below.

## Study design

- Freeze the existing 53 training, 10 validation, and 20 test cases.
  Use the split and label map from the selected Joint17 flow. Each
  baseline produces one multiclass mask with background 0 and structure
  IDs 1–17. Use RFSDP 1 and LFSDP 9 for the bilateral score.
- Train the four baselines on the same training CTs and supervision.
  Plan preprocessing and augmentation from training data. The shared
  trainer selects on the native-grid patient-macro mean across annotated
  validation structures. nnU-Net uses its own validation checkpoint
  selection on the same ten development cases.
- Run the baselines from CT alone, without ground-truth crops, class
  presence, or clicks. Native framework settings may differ. Record
  architecture, initialization, preprocessing, training budget, and
  checkpoint so the result can be interpreted as a pipeline comparison.
- Keep the existing Joint17 assisted result as a labeled reference.
  It receives ground-truth regions of interest and five corrective
  points per structure. A direct comparison of automatic performance
  would also need a separately validated CT-only Joint17 pipeline with
  localization and prompt generation derived from CT or model outputs.
- Assess Volume Dice and Surface Dice at 0.5 mm and 1 mm on the original
  CT grid. For non-FSDP and all structures, average over annotated
  classes within each patient, then over patients. For bilateral FSDP,
  score the union of labels 1 and 9 for each patient, then average over
  patients. Record predictions of labels without reference voxels
  separately. Their absence in the annotation alone does not establish
  whether an anatomical structure is absent.
- Report voxel accuracy, precision, recall, specificity, IoU, and HD95
  in millimetres with the same grouping. Accuracy covers the full native
  grid, so background can dominate it. Dice is the foreground F1 score.
  An empty prediction for a present structure receives zero overlap,
  precision, and recall. HD95 stays blank for empty predictions, and
  the report counts empty and HD95-evaluable masks.

| Comparator | Intended implementation |
| --- | --- |
| [3D U-Net](https://arxiv.org/abs/1606.06650) | Standard 3D convolutional U-Net |
| [nnU-Net](https://github.com/MIC-DKFZ/nnUNet) | nnU-Net v2 `3d_fullres` with training-derived planning |
| [MedNeXt](https://github.com/MIC-DKFZ/MedNeXt) | Official MedNeXt 3D implementation |
| [Swin UNETR](https://arxiv.org/abs/2201.01266) | Swin UNETR 3D implementation |

The earlier nnU-Net 3D result predicts FSDP only and was evaluated on
validation. It stays in the historical table. Both the older
non-FSDP-only Joint17 predecessor and test-time gap repair have different
contracts from this benchmark.

## Prepare and train on DGX

Run in a separate Conda environment so installing benchmark dependencies
does not change the live viewer environment. The MedNeXt package supplies
the network only. The shared trainer handles preprocessing and training.

```bash
cd ~/raid/Clara/fsdp-train
git pull --ff-only origin main
conda create -n joint17-bench --clone fsdp-med3d
conda activate joint17-bench
python -m pip install 'monai==1.5.1' 'nnunetv2==2.6.2'
python -m pip install --no-deps 'git+https://github.com/MIC-DKFZ/MedNeXt.git'
```

The shared trainer uses scratch initialization, 18 output channels
including background, 0.5 × 0.5 × 0.75 mm preprocessing, 96³ patches,
class-aware foreground sampling, AdamW and Dice/CE loss. The initial
budget is 100 epochs. nnU-Net uses its full-resolution configuration
with the 100-epoch trainer. The launcher fingerprints and plans nnU-Net
using the 53 training cases before adding validation to preprocessing and
writing the fixed fold. The resulting comparison is between pipelines.

```bash
mkdir -p logs/joint17_baselines
nohup bash scripts/run_joint17_baselines.sh train \
  >logs/joint17_baselines/train.log 2>&1 </dev/null &
tail -n 40 -F logs/joint17_baselines/train.log
```

The default run root is `outputs/private/joint17_baselines`. The
launcher chooses one free GPU and runs models sequentially. Set `GPU_ID`
to request an assigned GPU. It does not stop other tasks. Rerun the
training command on the same run root and epoch budget to continue from
checkpoints. Use `bash scripts/run_joint17_baselines.sh prepare` to stage
the 53 training and 10 validation volumes without a GPU.

If startup previously stopped after the data loader started, rerun the
same command. The launcher defaults to `nnUNet_compile=false` and
`nnUNet_n_proc_DA=0` to reduce startup overhead. Existing preprocessing
and compatible checkpoints are reused. The latest child exit and
available memory cgroup counters are recorded in
`outputs/private/joint17_baselines/nnunet_latest.process_exit.json`.

When the nohup log is quiet, check the newest `training_log_*.txt` under
`nnUNet_results/Dataset917_Joint17/nnUNetTrainer_100epochs__nnUNetPlans__3d_fullres/fold_0/`
within the run root. The native log shows epoch progress independently
of terminal output buffering. Check the child PID and GPU activity before
restarting a quiet job.

When all four training jobs finish, launch test inference and scoring.
The test phase stages only the saved test CTs for inference. It then
passes predictions to the scorer, which reads GT separately.

```bash
nohup bash scripts/run_joint17_baselines.sh test \
  >logs/joint17_baselines/test.log 2>&1 </dev/null &
tail -n 40 -F logs/joint17_baselines/test.log
```

Results are written to `outputs/private/joint17_baselines/comparison/`.

## Score externally produced predictions

Place each completed baseline's native label maps in the listed model
folder. Use `test_01.nii.gz` through `test_20.nii.gz` in each folder.
The scorer joins aliases to the frozen reference internally and does not
write source IDs in its CSVs.

```text
predictions/
  unet3d/
  nnunet3d/
  mednext/
  swin_unetr/
```

```bash
cd ~/raid/Clara/fsdp-train
conda activate fsdp-med3d
python scripts/score_joint17_comparison.py \
  --predictions outputs/private/joint17_baselines/predictions \
  --output outputs/private/joint17_baseline_comparison_v1
```

The scorer checks the frozen GT and Joint17 mask hashes, native geometry
and label IDs, and the reference metric values. It writes
`comparison.csv`, `per_patient.csv`, `per_structure.csv`, and
`summary.json` in a new private output folder.

`per_structure.csv` includes voxel counts for true positives, false
positives, false negatives, and true negatives. HD95 averages include only
defined values. Rescore saved masks into a new output folder to expand
an earlier report without running inference again.

## Test results, 22 December 2026

The DGX `summary.json` and supplied `comparison.csv` cover the same 20
held-out patients, with zero optimizer updates during evaluation.
The four automatic pipelines received CT alone. The Joint17 pipeline
uses SAM-Med3D Turbo with 3D CNN refinement and received the classes
present in ground truth (GT), GT-derived regions of interest, and five
GT-guided corrective points per class.

The current results cover five model/protocol combinations. The follow-up
below produces the five remaining combinations on the same test cohort.

All scores are percentages except HD95, which is in millimetres.
SD denotes Surface Dice. Counts per model were 20 bilateral FSDP masks,
151 non-FSDP masks, and 191 masks across all annotated labels. All scored
masks had a nonempty prediction and were evaluable for HD95. Voxel accuracy
is dominated by background in this cohort.

### CT-only results

#### Bilateral FSDP

| Model | Protocol | Volume Dice | SD 0.5 mm | SD 1 mm | Voxel accuracy | Precision | Recall | Specificity | IoU | HD95 (mm) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3D U-Net | CT-only | 17.65 | 38.04 | 48.06 | 99.9938 | 16.49 | 20.62 | 99.9964 | 10.00 | 57.95 |
| nnU-Net 3D | CT-only | 19.50 | 36.98 | 44.88 | 99.9937 | 17.72 | 23.27 | 99.9962 | 11.34 | 72.45 |
| MedNeXt | CT-only | 14.99 | 28.09 | 34.76 | 99.9915 | 11.75 | 25.92 | 99.9939 | 8.47 | 113.42 |
| Swin UNETR | CT-only | 16.32 | 32.77 | 40.89 | 99.9953 | 19.68 | 15.85 | 99.9980 | 9.44 | 81.61 |

#### Non-FSDP

| Model | Protocol | Volume Dice | SD 0.5 mm | SD 1 mm | Voxel accuracy | Precision | Recall | Specificity | IoU | HD95 (mm) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3D U-Net | CT-only | 37.47 | 36.47 | 42.96 | 99.9918 | 42.42 | 45.41 | 99.9970 | 25.90 | 92.96 |
| nnU-Net 3D | CT-only | 17.54 | 17.70 | 19.72 | 99.9823 | 15.89 | 32.45 | 99.9884 | 11.52 | 85.12 |
| MedNeXt | CT-only | 40.91 | 40.25 | 45.26 | 99.9917 | 41.03 | 50.78 | 99.9959 | 29.76 | 92.67 |
| Swin UNETR | CT-only | 30.49 | 26.59 | 29.69 | 99.9864 | 27.64 | 51.47 | 99.9909 | 21.07 | 112.57 |

#### All annotated labels

| Model | Protocol | Volume Dice | SD 0.5 mm | SD 1 mm | Voxel accuracy | Precision | Recall | Specificity | IoU | HD95 (mm) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3D U-Net | CT-only | 33.05 | 36.68 | 43.92 | 99.9929 | 36.87 | 39.97 | 99.9972 | 22.40 | 84.35 |
| nnU-Net 3D | CT-only | 16.27 | 18.69 | 21.25 | 99.9854 | 14.95 | 28.37 | 99.9904 | 10.51 | 80.55 |
| MedNeXt | CT-only | 35.15 | 37.46 | 42.85 | 99.9926 | 34.67 | 45.16 | 99.9961 | 25.06 | 95.09 |
| Swin UNETR | CT-only | 27.32 | 27.82 | 32.05 | 99.9888 | 25.82 | 43.64 | 99.9927 | 18.50 | 103.68 |

Among CT-only pipelines, nnU-Net 3D had the highest bilateral FSDP
Volume Dice (19.50%). 3D U-Net led on bilateral FSDP Surface Dice at both
tolerances and had the lowest bilateral FSDP HD95 (57.95 mm). MedNeXt
had the highest Volume Dice for non-FSDP (40.91%) and for all annotated
labels (35.15%). These rankings are descriptive for this test cohort.

### Joint17 GT-assisted reference

| Group | Volume Dice | SD 0.5 mm | SD 1 mm | Voxel accuracy | Precision | Recall | Specificity | IoU | HD95 (mm) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Bilateral FSDP | 42.23 | 72.42 | 82.61 | 99.9962 | 42.49 | 44.42 | 99.9979 | 27.31 | 3.12 |
| Non-FSDP | 85.26 | 92.42 | 96.42 | 99.9978 | 86.04 | 85.90 | 99.9990 | 75.18 | 1.08 |
| All annotated labels | 75.99 | 88.10 | 93.45 | 99.9979 | 76.76 | 77.15 | 99.9990 | 64.93 | 1.53 |

## Follow-up benchmark with both inference protocols

| Model | CT-only | GT-assisted |
| --- | --- | --- |
| 3D U-Net | Available | DGX run pending |
| nnU-Net 3D | Available | DGX run pending |
| MedNeXt | Available | DGX run pending |
| Swin UNETR | Available | DGX run pending |
| Joint17 | DGX run pending | Available |

Both comparisons use the same 20 held-out CTs, label IDs, native-grid
metrics, and patient-level aggregation. The published comparison should
give each protocol its own table and ranking.

- **CT-only.** Reuse the four existing baseline masks. Run Joint17 as a
  cascade with frozen 3D U-Net CT predictions providing class proposals,
  ROI locations, and pseudo prompts. For each proposed structure Joint17
  uses the largest connected proposal as its guide. A proposal that
  disappears when resampled stays available as a fallback in background
  voxels. Test annotations enter the scoring stage. Report the row as
  **Joint17 + 3D U-Net proposals**.
- **GT-assisted.** Reuse the frozen prompt-native Joint17 result. The
  four baseline pipelines each start from their existing segmentation
  restricted to the Joint17 class ROI. Each receives the GT-present
  class list and uses the same ROI, valid region, adaptive oracle rule,
  random seed, and five-click budget per class as Joint17. For these
  four models a shared deterministic adapter applies each positive or
  negative click as a local signed correction within 3 mm. Adaptive
  click coordinates depend on each model's errors. The results measure
  full pipelines with comparable GT access. The baseline adapters and
  Joint17's prompt decoder implement different responses to each click.
- **Validation and reporting.** Freeze the policy before the follow-up
  test run and exercise the cascade and adapter on the ten validation
  cases. The test run reuses the frozen checkpoints and verifies that
  historical results reproduce. The follow-up was designed after
  reviewing the initial results on these 20 cases. Report it as a
  follow-up on the same cohort.

### Run on DGX

Use the existing `joint17-bench` environment and the original baseline
run root with its development data, checkpoints, native predictions,
and comparison JSON. Once the updated scripts are on DGX, launch
validation followed by the test. Export `GPU_ID` with the physical GPU
index allocated for this benchmark.

```bash
cd ~/raid/Clara/fsdp-train
conda activate joint17-bench
mkdir -p logs/joint17_baselines
nohup bash -c '
  set -euo pipefail
  matched_gpu="$(python scripts/fsdp_research_gpu.py \
    --gpu-id "${GPU_ID:?Set GPU_ID to the allocated GPU}" --min-free-gib 48 \
    --output logs/joint17_baselines/matched_gpu.json)"
  export CUDA_VISIBLE_DEVICES="$matched_gpu"
  python -u scripts/run_joint17_matched.py validate
  python -u scripts/run_joint17_matched.py test
' >logs/joint17_baselines/matched_protocols.log 2>&1 </dev/null &
```

The workflow saves verified case checkpoints in
`outputs/private/joint17_baselines/matched_protocols_v1/`. After an
interrupted test, rerun the test stage on the same GPU allocation and
output path to resume those checkpoints. The run publishes
`comparison/ct_only.csv`, `comparison/gt_assisted.csv`, per-patient and
per-structure CSVs, and `protocols.json` after the full score succeeds.
Each protocol table contains five pipelines and three metric groups.
