# Joint17 benchmark against four 3D models

Compare Joint17 with 3D U-Net, nnU-Net v2 3D full-resolution, MedNeXt,
and Swin UNETR on the same 20 held-out patients. Report bilateral FSDP
and the 15 non-FSDP structures separately. The local workspace has the
frozen test metrics and one complete CT example. Training and inference
for the four new multiclass baselines need the DGX cohort.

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
The runner and data paths are configured locally. Actual training,
checkpoint selection, and baseline scores still require DGX execution.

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
`summary.json` in a new private output folder. The four new model scores
are pending training and DGX inference.

`per_structure.csv` includes voxel counts for true positives, false
positives, false negatives, and true negatives. HD95 averages include only
defined values. Rescore saved masks into a new output folder to expand
an earlier report without running inference again.
