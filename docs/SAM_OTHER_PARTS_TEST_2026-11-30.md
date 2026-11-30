# Frozen SAM other-parts test evaluation

The 30 November raw-data audit found 20 multiclass test annotation candidates in the mounted directory `~/xxdrive/normal case (86)`. The user then restored `labelsTr` and `ColorTable` to `~/raid/normal case_86`. The 14:45 DGX audit reports 20 multiclass candidates at the original manifest paths, alongside the 20 binary FSDP processed masks. Original manifest paths remain unchanged. Processed test masks contain only the FSDP union; these are not substituted for multiclass GT. The evaluation preflight still verifies ColorTables and CT/GT geometry for every test patient.

From the DGX project directory, with `fsdp-med3d` active:

```bash
git pull --ff-only origin main
FSDP_SOURCE_ROOT="$HOME/raid/normal case_86" \
GPU_ID=auto bash scripts/launch_sam_parts_test_nohup.sh
tail -n 60 -f logs/sam_parts_test/latest.log
```

The launcher excludes physical GPU0 by default and requires an idle GPU with 48GiB free. To use another eligible physical device, set `GPU_ID` to its index. Sharing is enabled only with `ALLOW_GPU_SHARING=1`; the free-memory check still applies. No other process is stopped. GPU selection is a launch-time check, not a reservation. The default PyTorch allocator cap is24GiB, configurable as described below. Existing training jobs and trained source checkpoints are not modified.

## CPU test cache before GPU launch

### Partial test ROI coverage, 1 December follow-up

DGX preparation stopped at test_03/class12 because some native GT lies outside the training-frozen input field. An explicit `SAM_TEST_ALLOW_PARTIAL_FOV=1` option now keeps that input field and scores the entire native GT. It verifies that native scoring patches retain every GT voxel, records target retention/outside-field counts in `roi_coverage.csv` and the summary, and counts missed GT as false negatives. No patient is discarded and input grids are not enlarged or retuned. This changes the earlier stop-on-partial-coverage policy; reports retain the selected policy. Strict full-retention checking remains the default.

```bash
GPU_ID=3 FSDP_SOURCE_ROOT="$HOME/raid/normal case_86" \
SAM_TEST_USE_CACHE=1 SAM_TEST_ALLOW_PARTIAL_FOV=1 SAM_TEST_CPU_THREADS=2 \
SAM_TEST_STAGED_LOAD=1 SAM_TEST_GPU_MEMORY_GIB=8 SAM_TEST_RELEASE_CACHE=1 \
bash scripts/launch_sam_parts_test_nohup.sh
```

Schema2binds the policy to the cache contract. New default directories are `sam_parts_test_cache_v2` for strict mode and `sam_parts_test_cache_v2_full_target` for partial input coverage with full-native scoring. Previous schema1cache files remain retained; the new directory is rebuilt from source data rather than silently reinterpreting those files. A customized `SAM_TEST_CACHE_DIR` must also point to a new directory. Preparation can resume within the same policy/code contract. Actual retention, full CUDA evaluation and final test scores still require DGX execution. This preprocessing exception is separate from earlier root-issued SIGTERM events.

Set `SAM_TEST_USE_CACHE=1` to separate test preprocessing from GPU inference. The launcher first runs `prepare_sam_parts_test_cache.py` with an empty `CUDA_VISIBLE_DEVICES`, before GPU selection or evaluator startup. It uses the original test preflight and frozen training plans/normalization, saves each full native CT/17-class GT/geometry once and each GT-present non-FSDP class view as a CPU `.pt` file, like the training view cache. No model is built, no CUDA API is called by preparation and no optimizer is created. This remains GT-assisted evaluation; caching GT does not make inference automatic.

```bash
GPU_ID=3 FSDP_SOURCE_ROOT="$HOME/raid/normal case_86" \
SAM_TEST_USE_CACHE=1 SAM_TEST_CPU_THREADS=2 \
SAM_TEST_STAGED_LOAD=1 SAM_TEST_GPU_MEMORY_GIB=8 SAM_TEST_RELEASE_CACHE=1 \
bash scripts/launch_sam_parts_test_nohup.sh
```

The default cache is `outputs/private/sam_parts_test_cache_v1`; `SAM_TEST_CACHE_DIR` overrides it. The CPU phase runs in the foreground and logs to `logs/sam_parts_test/latest.cache.log`. GPU selection and background inference start only after cache preparation/verification succeeds. The evaluator receives `--cache-dir`, verifies the completed20-patient cache contract, and reads each native case and class view lazily with checksum checks. It does not reopen or resample original CT/GT files during GPU evaluation. Existing final scoring, native exports and patient gallery remain active.

The cache contract binds the checkpoint, manifest, training audit, mapping, plans, normalization and preprocessing code. Files and JSON records are written by temporary-file replacement. A per-patient record is committed only after all of its views finish; interrupted preparation can resume at the first unfinished patient. A file lock prevents simultaneous preparation of one cache. The launcher passes `--resume`; this resumes CPU staging only and never restarts a terminated GPU evaluator. Completed caches are checksum-verified and reused. Incompatible contracts or corrupted completed files fail rather than being silently rebuilt. Use a separate cache directory for intentionally changed preprocessing. Original input hashes and unused-label naming differences are retained in the prepared manifest.

At least12GiBofdiskspace is preserved before each tensor write for later exports; full cache size depends on native scan dimensions and annotated class count. Partial completed patients are retained if space runs short. No patient is dropped or grid retuned to make the cache fit. Cache, images, patient metadata and model outputs remain private and ignored by Git.

Local synthetic fixtures verify20-patient/40-view coverage, CPU-only preparation, native CT/GT/geometry preservation, exact real-preprocessing tensor roundtrip, unchanged five-point seeds/composed predictions, interrupted preparation recovery and rejection of corruption/changed contracts/missing classes. Launcher checks verify CPU preparation precedes GPU selection and that preparation failure starts no GPU evaluation. Full model CUDA parity, actual cache size, test scores and the root-SIGTERM cause still require DGX verification.

## Optional staged model transfer

The user proposed a sudden-load hypothesis after repeated external SIGTERM events. The immediate sender was a root-owned bash process; no server rule or load threshold has been identified. The following option tests gentler execution pacing without disabling signal handling or restarting terminated evaluations:

```bash
GPU_ID=1 FSDP_SOURCE_ROOT="$HOME/raid/normal case_86" \
SAM_TEST_STAGED_LOAD=1 SAM_TEST_CPU_THREADS=2 \
bash scripts/launch_sam_parts_test_nohup.sh
```

The original checkpoint is still strictly loaded on CPU. Registered model tensors then move to GPU in child-before-parent module order, synchronizing each transfer and pausing0.1seconds between modules. The launcher caps OpenMP/MKL/OpenBLAS, PyTorch intra-op and SimpleITK worker threads at the requested count. Classes remain sequential, with a1second pause after each completed class. Optional overrides are `SAM_TEST_TRANSFER_PAUSE_SECONDS` and `SAM_TEST_CLASS_PAUSE_SECONDS`, each0to10seconds. Transfer stages record module progress and CUDA allocated/reserved memory. Execution settings are saved in config and final summary.

This changes transfer pacing and CPU concurrency, not trained weights, per-class grids, normalization, five-point prompting, threshold or scoring. Original CUDA/BF16 inference and the24GiBPyTorch allocator cap remain. Total resident model size and the activation peak within a single forward pass are not reduced; this is not a hard GPU-utilization limit. Full CPU checkpoint loading is not streamed. The original non-staged mode remains the default. SIGTERM is still recorded and honored, and the launcher performs no retry. If termination recurs, preserve the logs for the server administrator rather than repeatedly relaunching.

Local checks cover module transfer order and synchronization with mocked CUDA, exact CPU model state/output preservation and unchanged five-point composition under pauses. Actual CUDA model parity, DGX execution and the sudden-load hypothesis remain unverified.

### Smaller allocator budget and cache release

`SAM_TEST_GPU_MEMORY_GIB` now sets the same budget in GPU selection and the child PyTorch allocator. It accepts integer1to24GiB and defaults to24. This is a maximum for the PyTorch CUDA allocator, not an upfront reservation, allocation-rate limit, or total process/NVML memory ceiling. The CUDA context and libraries can consume memory outside that allocator. `SAM_TEST_RELEASE_CACHE=1` releases unused cached CUDA blocks after each class and records current allocated/reserved and peak allocated memory. Live model weights and working activations are retained as needed.

For a single bounded run with an8GiBallocator budget:

```bash
GPU_ID=1 FSDP_SOURCE_ROOT="$HOME/raid/normal case_86" \
SAM_TEST_STAGED_LOAD=1 SAM_TEST_CPU_THREADS=2 \
SAM_TEST_GPU_MEMORY_GIB=8 SAM_TEST_RELEASE_CACHE=1 \
bash scripts/launch_sam_parts_test_nohup.sh
```

Each class still uses the full frozen model and grid. If one class needs more than the allocator budget, evaluation stops with an OOM rather than reducing the grid, changing precision or retrying. Sequential execution, fixed prompting/scoring and signal handling remain unchanged. The user's staged attempt ended with SIGTERM from root PID930395 while the last reported PyTorch reserved value was4MiB; this does not establish a large-VRAM trigger. A smaller cap is a user-requested resource bound, not a proven fix for that root-issued stop. Actual memory needs and successful completion remain unverified on DGX.

## Inputs and preflight

- Frozen original 20-patient test membership is verified against the manifest and disjoint train/validation membership.
- The selected non-FSDP run is `sam_other_parts_20261127T084702Z_384068`. Its `model_best.pth` must match the validation summary checksum and checkpoint metadata.
- The training audit, manifest checksum, class mapping, computational helper hashes, SAM source, foundation configuration and package versions are verified.
- CT is read from the existing processed native CT when available, with the raw dataset as fallback. Native scalar image geometry must match the raw multiclass GT. CT must be finite and nonconstant, and must not consist entirely of label IDs0..17.
- GT is read from the raw dataset's `labelsTr`, and mapping from its `ColorTable`. Names must match the training mapping for every label with any native GT voxels. A different name on a label with exactly zero native voxels is retained as source metadata and recorded in `inputs.json` and `summary.json`; no voxel labels or ColorTables are edited. RFSDP/LFSDP voxel counts must match the frozen manifest. In direct mode each source file is hashed at preflight and checked again before inference. In cache mode original files are verified during CPU staging, their hashes are retained, and staged file hashes are checked before cached data are loaded for inference.
- All20patients pass preflight before the model is loaded. A missing, mismatched or unscorable patient stops evaluation; no patient is silently removed.

## Protocol

This is **assisted test evaluation** of15non-FSDP classes. Class presence, ROI centers and five corrective oracle points are derived from test GT, matching the assisted validation protocol. RFSDP1/LFSDP9 are excluded from the predictions and metrics. Frozen training-derived normalization and per-class grids are reused. No optimizer, backward pass, threshold search, model selection or test-driven grid adjustment is performed. A target extending beyond the frozen field causes failure rather than retuning.

Each class's fifth-point logits are restored to native geometry. The greatest positive logit wins at overlaps, with nonpositive voxels assigned background (sigmoid threshold0.5). Metrics are computed on this final mutually exclusive class map. Per-class scores are averaged over GT-present classes within each patient, then across all20test patients. Absent-class localization remains outside this protocol. The 85.7441% Volume Dice reported previously is still a validation result; the independent test score is unknown until this evaluation completes.

## Outputs

The launcher prints a unique directory under `outputs/private/sam_parts_test_*`; its path is also saved in `logs/sam_parts_test/latest_output.txt`.

- `summary.json`: complete only after all20patients finish; scores, assisted protocol and checkpoint identity.
- `patients.csv`, `case_classes.csv`: patient and structure scores, TP/FP/FN, precision, recall, Volume Dice, Surface Dice0.5/1mm and HD95.
- `volumes/test_XX/`: CT, original17-class GT, non-FSDP GT and non-FSDP prediction, all at original CT size/spacing/origin/direction.
- `figures/`: each patient's overview and each annotated structure, with registered CT/GT/prediction/error views. Native index planes with largest GT-or-prediction area are displayed and labeled as such; the full NIfTI files retain every slice.
- `index.html`: offline gallery of every evaluated patient and annotated structure.
- `*_images.tar.gz`: figures, gallery and scores for transfer to the reporting workspace/PPT; native volumes remain on DGX separately.
- `inputs.json`: private source paths, patient mapping, checksums and counts, excluded from the image archive.

`failure.json` and `progress.json` identify incomplete runs. Existing output directories are never overwritten. The script requires12GiBfree at startup and checks the2GiBfloor between patient exports.

Local verification: seven CPU tests cover source mappings/counts/geometry, frozen five-point inference under `inference_mode`, class overlap handling, rejection of truncated test ROI without grid changes, scoring the final map, GPU selection failure, and truthful test labeling in the gallery. Full checkpoint inference, actual test scores, CT visuals and PPT additions require the DGX run and subsequent artifact transfer.

Follow-up: the first DGX preflight stopped at `test_06` because ColorTable ID3 is named RANC, while training uses RSAC. The user verified 1,537 native voxels at ID2 and zero voxels at ID3; all other test patient tables match. The evaluator now accepts and records only naming differences for zero-voxel classes. Names on any populated class (including FSDP1/9) remain strict. Three added tests verify unchanged source metadata/targets, rejection of populated differences, and retention of the patient with recorded provenance; all ten CPU tests pass. The earlier preflight failure occurred before model inference.

## Diagnosing a stopped evaluation

The next DGX attempt verified all20test inputs, but the evaluator PID was absent from `ps`, the log had no traceback and progress still reported preflight. This establishes process exit, not its cause. An external signal, CPU/cgroup memory termination or another native failure cannot be distinguished from that old log alone.

The launcher now starts a supervisor that runs exactly one evaluator child, records its PID/command and exit code/signal in the log directory, and forwards SIGTERM/SIGINT rather than restarting a terminated job. `logs/sam_parts_test/latest.pid` identifies the supervisor; `latest.child.json` identifies the actual evaluator. `latest.process_exit.json` is written when the supervisor observes completion. The record includes cgroup-v2 memory counters where readable without sudo; counters can cover other processes too, so a change alone does not prove this child's cause of death. If the supervisor is also killed uncatchably, an exit record cannot be guaranteed.

Evaluator progress is saved atomically before CUDA checks, SAM construction, CPU checkpoint loading/application, GPU transfer, each patient's input loading, each class's preparation/inference/native restoration, scoring and exports. A stage names the operation about to run. Existing trained core implementations, model weights and evaluation recipe are unchanged. Fifteen local tests pass:11evaluation/report/launcher tests plus4supervisor tests for success, nonzero exit, SIGTERM and launch failure. Actual DGX cause and test metrics remain pending.

```bash
cat logs/sam_parts_test/latest.child.json
cat logs/sam_parts_test/latest.process_exit.json
cat "$(cat logs/sam_parts_test/latest_output.txt)/progress.json"
```

The exit-record path is expected to be absent while a supervised evaluation is still running.

The first supervised DGX attempt exited with `SIGTERM` after about46seconds. Model loading and the first class inference succeeded; termination followed preparation of test_01/class3. The supervisor received no termination signals. Measured cgroup memory limits were unlimited and all OOM counters were zero before and after. This does not identify the sender or establish a system-wide memory diagnosis. It does not support blaming the model loss, dataset size or a CUDA OOM.

The launcher now delegates through `run_sam_parts_test_observed.py`, which installs the existing `fsdp_signal_provenance` module before importing PyTorch/SimpleITK and native threads. On supported Linux it records the immediate SIGTERM sender PID/UID, signal code and best-effort `/proc` comm/executable. It then terminates with SIGTERM, without retries or ignoring the stop request. Source files and inference recipe stay fixed. A forwarding process may be the immediate sender rather than the original initiator. The setup file records whether observation was enabled; pre-existing signal dispositions/masks are preserved if observation cannot be installed.

```bash
cat logs/sam_parts_test/latest.signal_setup.json
cat logs/sam_parts_test/latest.signal.json
```

The sender record appears only after SIGTERM is observed. Local checks:21tests pass and1Linux-only real-signal test is skipped on the macOS workspace; the observer-to-evaluator startup order and argument forwarding are covered. Capturing the actual DGX sender requires one controlled diagnostic run.

## Export CT and GT immediately using CPU

The user supplied a signal provenance record showing the immediate SIGTERM sender as a root-owned bash process (UID0), not the Python supervisor. The initiating server rule remains unknown. To obtain the already available data without model inference, run this separate CPU-only exporter:

```bash
python scripts/export_test_ct_gt.py --output outputs/private/test_ct_gt_ready
```

This script imports no PyTorch, loads no model and opens no CUDA device. It packages existing native CT/original multiclass GT/ColorTables for all20frozen test patients, validates CT/GT scalar geometry, GT IDs and manifest FSDP counts, and enforces matching names for populated classes. Zero-voxel name differences remain recorded. It preserves original volume files byte-for-byte, stores SHA256 values and uses a plain `.tar` because the source NIfTIs are already compressed. A partial archive is renamed only after all20pairs are packaged. Existing output directories are rejected. Local checks verify all20paired tar members and checksums on synthetic fixtures, and reject a binary FSDP mask as multiclass GT;2tests pass. Actual data export still requires DGX execution.

`test_ct_gt_all20.tar` contains the original full volumes and ColorTables. `test_ct_gt_images.tar.gz` contains20CPU-rendered CT/GT overviews plus metadata for transfer to the reporting workspace. The image panels display the largest annotated non-FSDP area in each native index axis with a5mm display margin; volumes retain every slice. Figures explicitly state that predictions and test scores are pending. This supplies CT/GT evidence, not the client's completed CT/GT/prediction comparison. `--no-figures` can package volumes alone. No claim is made that CPU export can bypass or resolve a server termination policy.
