# December 2026 experiment logbook

## 1 December: explicit GPU0selection after successful test cache preparation

DGX reported a verified20-patient test cache but no GPU candidates and `excluded=['0']` when GPU0was requested. This identifies filtering before capacity inspection, not another SIGTERM or proof that all devices are busy. Fixed the launcher to default to no exclusion for an explicitGPU0request while retaining GPU0exclusion for automatic selection. An explicitly empty `EXCLUDE_GPU_IDS` now stays empty instead of reverting to0. Other explicit exclusions remain respected. The launcher prints requested device/exclusions before selection. The regression test captures selector arguments for GPU0and an empty exclusion list. Cache contracts and model/preprocessing source files were not changed, so the completed cache remains reusable. Actual GPU0availability and successful inference remain to be verified on DGX.

## 1 December: partial test ROI coverage during CPU cache preparation

The user's DGX screenshot shows CPU staging reached test_03/class12, where the training-frozen detail field failed the full-retention check. Some GT is outside the input field. The screenshot does not quantify retention. This is a Python preprocessing exception before GPU inference, distinct from the earlier root-issued SIGTERM events.

Added explicit `SAM_TEST_ALLOW_PARTIAL_FOV=1` support in preparation and evaluation. Input shape/spacing, checkpoint, normalization, five-point prompting and native metrics stay fixed. Full native GT is retained and verified by voxel count; missed portions contribute false negatives instead of being removed from scoring. Retention/outside-field counts are exported in `roi_coverage.csv` and summary. Strict full-retention checking remains the default. This is an explicit evaluation-policy change from the earlier stop condition, not a new trained model or a GT-driven ROI enlargement.

Cache schema2binds this policy and uses separate new directories. Previous cache data are retained and not silently migrated; the updated cache must be prepared from original data. Existing interrupted preparation recovery applies within the new contract. A Bash3empty-array expansion issue discovered by the cache-launcher regression test was corrected.

Synthetic regression tests exercise real preprocessing with a target extending beyond the fixed field, verify the full native GT denominator and nonzero false negatives, reject lost native scoring GT, and reject caches under the wrong coverage policy. Full trained-model CUDA execution, retention for the actual test_03/class12 and final scores remain unverified. Earlier validation85.7441%VolumeDice is still a validation result, not a completed test result. Root SIGTERM handling is unchanged.
