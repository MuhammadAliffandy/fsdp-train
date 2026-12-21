#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
phase="${1:-train}"
root="${JOINT17_BASELINE_ROOT:-outputs/private/joint17_baselines}"
flow="${JOINT17_FLOW_DIR:-runs/sam_fsdp_flow_v1}"
test_root="${JOINT17_TEST_ROOT:-outputs/private/joint17_cohort_v1/test}"
dataset=Dataset917_Joint17
trainer=nnUNetTrainer_100epochs
epochs="${JOINT17_TORCH_EPOCHS:-100}"
models=(unet3d mednext swin_unetr)
mkdir -p "$root"
root="$(cd "$root" && pwd)"
exec 9>"$root/launch.lock"
flock -n 9 || { echo "Another baseline job holds $root/launch.lock" >&2; exit 1; }

prepare() {
    python -u scripts/prepare_joint17_baselines.py "$1" --root "$root" --flow "$flow" --test-root "$test_root"
}

if [[ "$phase" == prepare ]]; then
    prepare development
    exit
fi
if [[ "$phase" != train && "$phase" != test ]]; then
    echo "Use prepare, train, or test" >&2
    exit 2
fi

export nnUNet_raw="$root/nnUNet_raw"
export nnUNet_preprocessed="$root/nnUNet_preprocessed"
export nnUNet_results="$root/nnUNet_results"
nnunet_run="$nnUNet_results/$dataset/${trainer}__nnUNetPlans__3d_fullres/fold_0"
for command in nnUNetv2_plan_and_preprocess nnUNetv2_preprocess nnUNetv2_train nnUNetv2_predict; do
    command -v "$command" >/dev/null || { echo "Missing $command. See docs/JOINT17_MODEL_COMPARISON.md." >&2; exit 1; }
done
python -c 'import monai; from nnunet_mednext.network_architecture.mednextv1.create_mednext_v1 import create_mednext_v1; from nnunetv2.training.nnUNetTrainer.variants.training_length.nnUNetTrainer_Xepochs import nnUNetTrainer_100epochs'

gpu_args=(--gpu-id "${GPU_ID:-auto}" --min-free-gib "${JOINT17_MIN_GPU_GIB:-48}" --output "$root/gpu.json")
if [[ "${JOINT17_GPU_ALLOW_SHARING:-0}" == 1 ]]; then
    gpu_args+=(--allow-sharing)
fi
gpu="$(python scripts/fsdp_research_gpu.py "${gpu_args[@]}")"
export CUDA_VISIBLE_DEVICES="$gpu"

if [[ "$phase" == train ]]; then
    prepare development
    python -m pip freeze >"$root/training_environment.txt"
    for model in "${models[@]}"; do
        python -u scripts/train_joint17_baseline.py smoke --model "$model"
    done
    if [[ ! -f "$root/nnunet_training_only_plan.ready" ]]; then
        prepare nnunet-plan
        nnUNetv2_plan_and_preprocess -d 917 -c 3d_fullres --verify_dataset_integrity
        touch "$root/nnunet_training_only_plan.ready"
    fi
    if [[ ! -f "$root/nnunet_validation_preprocessed.ready" ]]; then
        prepare nnunet-train
        nnUNetv2_preprocess -d 917 -c 3d_fullres
        touch "$root/nnunet_validation_preprocessed.ready"
    fi
    if [[ ! -f "$nnunet_run/checkpoint_final.pth" ]]; then
        resume=()
        if [[ -f "$nnunet_run/checkpoint_latest.pth" || -f "$nnunet_run/checkpoint_best.pth" ]]; then
            resume+=(--c)
        fi
        attempt="nnunet_train_$(date -u +%Y%m%dT%H%M%SZ)_$$"
        ln -sfn "$attempt.process_exit.json" "$root/nnunet_latest.process_exit.json"
        export nnUNet_compile="${nnUNet_compile:-false}"
        export nnUNet_n_proc_DA="${nnUNet_n_proc_DA:-0}"
        echo "Starting nnU-Net: nnUNet_compile=$nnUNet_compile, nnUNet_n_proc_DA=$nnUNet_n_proc_DA"
        OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}" \
            python -u scripts/watch_sam_parts_test_process.py \
                --record-prefix "$root/$attempt" -- \
                nnUNetv2_train 917 3d_fullres 0 -tr "$trainer" "${resume[@]}" 9>&-
    fi
    for model in "${models[@]}"; do
        python -u scripts/train_joint17_baseline.py train --root "$root" --model "$model" --epochs "$epochs"
    done
    touch "$root/training.ready"
    echo "All four training runs complete. No test CTs staged by this phase."
    exit
fi

if [[ ! -f "$root/training.ready" || ! -f "$nnunet_run/checkpoint_best.pth" ]]; then
    echo "Complete the training phase before running test inference." >&2
    exit 1
fi
if [[ -e "$root/comparison/summary.json" ]]; then
    echo "Comparison is already saved at $root/comparison/summary.json"
    exit
fi
if [[ ! -d "$root/test_images" ]]; then prepare test-ct; fi
mkdir -p "$root/predictions/nnunet3d"
nnUNetv2_predict -i "$root/test_images" -o "$root/predictions/nnunet3d" \
    -d 917 -c 3d_fullres -f 0 -tr "$trainer" -chk checkpoint_best.pth
for model in "${models[@]}"; do
    python -u scripts/train_joint17_baseline.py predict --root "$root" --model "$model"
done
python -u scripts/score_joint17_comparison.py --test-root "$test_root" \
    --predictions "$root/predictions" --output "$root/comparison"
