#!/usr/bin/env python3
"""Evaluate five Joint17 pipelines under CT-only and GT-assisted protocols."""
import argparse
import fcntl
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.ndimage import find_objects, label as components
import SimpleITK as sitk
import torch

import physical_fsdp as physical
import sam_other_parts_data as views
from audit_sam_fsdp_merge import load_model
from evaluate_sam_joint17_cohort import frozen_source
from fsdp_research_metrics import surface_metrics
from fsdp_research_model import run_sample
from sam_parts_test_cache import atomic_json, read
from sam_refine32 import next_click
from score_joint17_comparison import (
    MODELS, cohort, compare_masks, evaluate, read_mask, verified_artifact,
)
from train_fsdp_research import allocator_limit
from train_joint17_baseline import build_network, checkpoint_path, predict_mask

PROPOSER = "unet3d"
CLICKS = 5
RADIUS_MM = 3.0
SEED = 2026


def present_labels(array):
    return [int(value) for value in np.unique(array) if value]


def click_seed(case, label):
    return SEED + int(case.rsplit("_", 1)[1]) * 100 + label


def guidance_case(ct, alias, guide):
    raw = physical.xyz(ct)
    if raw.shape != guide.shape or not np.isfinite(raw).all() or not np.isin(guide, range(18)).all():
        raise ValueError(f"{alias}: invalid CT or guidance geometry/labels")
    return dict(case=alias, raw_native=raw, native_target=guide, native=physical.geometry(ct))


def merge_logits(prediction, best, logits, sample, label):
    restored = physical.restore_logits(logits, sample)
    if not np.isfinite(restored).all():
        raise ValueError("Nonfinite native logits")
    offset = sample["metadata"]["crop_offset_xyz"]
    section = tuple(slice(start, start + length) for start, length in zip(offset, restored.shape))
    score_patch = best[section]
    take = restored > score_patch
    prediction_patch = prediction[section]
    prediction_patch[take] = label
    score_patch[take] = restored[take]


def automatic_joint17(ct, proposal, alias, model, bundle, device):
    """The only case-specific guide is the 3D U-Net prediction from CT."""
    case = guidance_case(ct, alias, proposal)
    prediction = np.zeros(proposal.shape, np.uint8)
    best = np.zeros(proposal.shape, np.float32)
    fallback = []
    regions = [(label, box) for label, box in enumerate(find_objects(proposal, max_label=17), 1)
               if box is not None]
    for label, box in regions:
        # Center each ROI on the largest 6-connected proposed component.
        region, _ = components(proposal[box] == label)
        largest = np.argmax(np.bincount(region.ravel())[1:]) + 1
        guide = np.zeros_like(proposal)
        guide[box] = np.where(region == largest, label, 0)
        try:
            sample = views.make_view({**case, "native_target": guide}, label,
                                     bundle["plans"][str(label)], bundle["normalization"])
        except ValueError as exc:
            # Thin proposals can disappear at either view's sampling resolution.
            if str(exc) not in {
                "Invalid physical model-grid image/target/validity",
                f"{alias}/class{label}: target lost in SAM context",
            }:
                raise
            fallback.append(label)
            continue
        with torch.inference_mode():
            _, outputs = run_sample(model, sample, device, click_seed(alias, label))
        logits = outputs[CLICKS]["refined"][0, 0].float().cpu().numpy()
        merge_logits(prediction, best, logits, sample, label)
    # Preserve an unrefinable proposal only where Joint17 left background.
    retain = (prediction == 0) & np.isin(proposal, fallback)
    prediction[retain] = proposal[retain]
    return prediction, fallback


def correct_with_clicks(initial, target, valid, spacing, seed):
    """Fixed, local click adapter for networks whose heads do not accept points."""
    values = np.where(initial & valid, 1.0, -1.0).astype(np.float32)
    target_tensor = torch.from_numpy(np.asarray(target, dtype=bool))[None, None]
    valid_tensor = torch.from_numpy(np.asarray(valid, dtype=bool))[None, None]
    generator = np.random.default_rng(seed)
    history = {}
    for _ in range(CLICKS):
        point, label = next_click(torch.from_numpy(values)[None, None], target_tensor, valid_tensor, generator)
        center = point.reshape(3).numpy().astype(int)
        sign = 1 if label.item() else -1
        history[tuple(center)] = sign
        radius = np.ceil(RADIUS_MM / spacing).astype(int)
        start = np.maximum(0, center - radius)
        stop = np.minimum(values.shape, center + radius + 1)
        section = tuple(slice(lo, hi) for lo, hi in zip(start, stop))
        offsets = np.ogrid[section]
        distance2 = sum(((axis - c) * step) ** 2 for axis, c, step in zip(offsets, center, spacing))
        delta = 2 * sign * np.maximum(1 - distance2 / RADIUS_MM**2, 0)
        values[section] += delta.astype(np.float32)
        for position, previous_sign in history.items():
            values[position] = previous_sign * max(2.0, abs(values[position]))
    return np.where(valid, values, -30.0)


def assisted_baselines(ct, truth, initial_masks, alias, bundle):
    case = guidance_case(ct, alias, truth)
    outputs = {model: np.zeros(truth.shape, np.uint8) for model in initial_masks}
    best = {model: np.zeros(truth.shape, np.float32) for model in initial_masks}
    for label in present_labels(truth):
        # Identical GT-derived ROI/view and valid click region as Joint17.
        sample = views.make_view(case, label, bundle["plans"][str(label)], bundle["normalization"])
        target = sample["target"][0, 0].numpy()
        valid = sample["valid"][0, 0].numpy()
        spacing = np.asarray(sample["grid"]["spacing"])
        for model, mask in initial_masks.items():
            crop = sitk.RegionOfInterest(mask, sample["native"]["size"],
                                         sample["metadata"]["crop_offset_xyz"])
            binary = sitk.Equal(crop, label)
            initial = physical.xyz(physical.resample(binary, sample["grid"], sitk.sitkNearestNeighbor,
                                                      pixel=sitk.sitkUInt8)).astype(bool)
            logits = correct_with_clicks(initial, target, valid, spacing, click_seed(alias, label))
            merge_logits(outputs[model], best[model], logits, sample, label)
    return outputs


def save_mask(mask, reference, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.tmp.nii.gz")
    sitk.WriteImage(physical.image_xyz(mask, physical.geometry(reference)), str(temporary), True)
    temporary.replace(destination)


def proposer_model(root, device, development_hash):
    state = torch.load(checkpoint_path(root, PROPOSER), map_location="cpu", weights_only=True)
    contract = state["contract"]
    if (not state["complete"] or contract["model"] != PROPOSER
            or contract["development_sha256"] != development_hash
            or contract["trainer_sha256"] != views.digest(Path(__file__).with_name("train_joint17_baseline.py"))):
        raise ValueError("Expected the completed 3D U-Net checkpoint for the frozen development cohort")
    model = build_network(PROPOSER).to(device).eval()
    model.load_state_dict(state["best"])
    return model


def validate(root, output, manifest, contract, bundle, joint17, device):
    development = root / "development"
    val = manifest["splits"]["val"]
    if (len(set(val)) != 10 or any(not name.startswith("val_") for name in val)
            or manifest["test_images_read"]):
        raise ValueError("Expected the frozen ten-case validation cohort")
    network = proposer_model(root, device, contract["development_sha256"])
    measurements = []
    for alias in val:
        ct = sitk.ReadImage(str(development / "val" / "images" / f"{alias}_0000.nii.gz"))
        initial = predict_mask(network, ct, device)
        proposal = physical.xyz(initial)
        # Complete the automatic path before opening the validation annotation.
        automatic, fallback = automatic_joint17(ct, proposal, alias, joint17, bundle, device)
        _, truth, labels = read_mask(development / "val" / "labels" / f"{alias}.nii.gz", ct)
        assisted = assisted_baselines(ct, truth, {PROPOSER: initial}, alias, bundle)[PROPOSER]
        measurements.append({
            "case": alias, "projection_fallback_labels": fallback,
            "unet_ct_only": compare_masks(truth, proposal, ct.GetSpacing(), labels, surface_metrics)[0],
            "joint17_ct_only": compare_masks(truth, automatic, ct.GetSpacing(), labels, surface_metrics)[0],
            "unet_gt_assisted": compare_masks(truth, assisted, ct.GetSpacing(), labels, surface_metrics)[0],
        })
        print(f"{alias}: validation complete", flush=True)
    atomic_json(output / "validation.json", dict(complete=True, contract=contract, cases=measurements))


def test(root, test_root, output, contract, bundle, joint17, device):
    receipt = read(output / "validation.json")
    if not receipt["complete"] or receipt["contract"] != contract or len(receipt["cases"]) != 10:
        raise ValueError("Run validation with the same frozen policy and checkpoints before testing")
    summary, cases = cohort(test_root)
    if summary["checkpoint_sha256"] != contract["joint17_checkpoint_sha256"]:
        raise ValueError("Joint17 test reference uses a different checkpoint")
    historical = read(root / "comparison" / "summary.json")
    if historical["joint17_checkpoint_sha256"] != summary["checkpoint_sha256"]:
        raise ValueError("Historical benchmark uses a different test reference")
    prediction_root = root / "predictions"
    expected = {f"{row['case']}.nii.gz" for row in cases}
    for model in MODELS:
        if {path.name for path in (prediction_root / model).glob("*.nii.gz")} != expected:
            raise ValueError(f"{model}: missing or unexpected saved CT-only case masks")

    for row in cases:
        alias, source_id = row["case"], row["original_ct_id"]
        folder = test_root / source_id
        provenance = read(folder / "summary.json")
        if (not provenance["complete"] or provenance["case"] != alias
                or str(provenance["source_id"]) != source_id
                or provenance["contract"]["checkpoint_sha256"] != summary["checkpoint_sha256"]):
            raise ValueError(f"{alias}: frozen test artifact provenance differs")
        hashes = provenance["artifacts"]
        ct_path = verified_artifact(folder, f"{source_id}_CT.nii.gz", hashes)
        initial_paths = {model: prediction_root / model / f"{alias}.nii.gz" for model in MODELS}
        inputs = dict(ct=hashes[ct_path.name], gt=hashes[f"{source_id}_GT.nii.gz"],
                      predictions={model: views.digest(path) for model, path in initial_paths.items()})
        done = output / "cases" / f"{alias}.json"
        paths = {model: Path("gt_assisted") / model / f"{alias}.nii.gz" for model in MODELS}
        paths["joint17"] = Path("ct_only") / "joint17" / f"{alias}.nii.gz"
        if done.exists():
            record = read(done)
            if (record["contract"] != contract or record["inputs"] != inputs
                    or any(views.digest(output / path) != record["masks"][model] for model, path in paths.items())):
                raise ValueError(f"{alias}: completed output has different inputs or content")
            print(f"{alias}: retained verified checkpoint", flush=True)
            continue

        ct = sitk.ReadImage(str(ct_path))
        initial_masks = {}
        for model, path in initial_paths.items():
            image, array, _ = read_mask(path, ct)
            initial_masks[model] = image
            if model == PROPOSER:
                automatic, fallback = automatic_joint17(ct, array, alias, joint17, bundle, device)
                save_mask(automatic, ct, output / paths["joint17"])
            del array

        gt_path = verified_artifact(folder, f"{source_id}_GT.nii.gz", hashes)
        _, truth, _ = read_mask(gt_path, ct)
        for model, mask in assisted_baselines(ct, truth, initial_masks, alias, bundle).items():
            save_mask(mask, ct, output / paths[model])
        done.parent.mkdir(exist_ok=True)
        atomic_json(done, dict(contract=contract, inputs=inputs, projection_fallback_labels=fallback,
                              masks={model: views.digest(output / path) for model, path in paths.items()}))
        print(f"{alias}: Joint17 CT-only and four GT-assisted baselines saved", flush=True)

    with TemporaryDirectory(dir=output, prefix=".score-") as staging:
        report = Path(staging) / "comparison"
        evaluate(test_root, prediction_root, report, surface_metrics, matched_root=output,
                 baseline_reference=historical)
        atomic_json(report / "protocols.json", {
            "contract": contract,
            "ct_only": {
                "baselines": "Frozen full-CT automatic predictions",
                "joint17": "3D U-Net CT predictions supply class proposals and pseudo prompts",
            },
            "gt_assisted": {
                "shared_oracle": "GT class presence, GT-derived ROI, and five adaptive points per class",
                "baselines": "Frozen CT prediction in the shared ROI with the same local click adapter",
                "joint17": "Frozen prompt-native Joint17 prediction",
            },
        })
        report.rename(output / "comparison")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("validate", "test"))
    parser.add_argument("--root", type=Path, default=Path("outputs/private/joint17_baselines"))
    parser.add_argument("--flow", type=Path, default=Path("runs/sam_fsdp_flow_v1"))
    parser.add_argument("--test-root", type=Path, default=Path("outputs/private/joint17_cohort_v1/test"))
    args = parser.parse_args()
    root = args.root.resolve()
    output = root / "matched_protocols_v1"
    output.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (output / "launch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (output / "comparison" / "summary.json").exists():
            print(f"Comparison already saved at {output / 'comparison'}", flush=True)
            return
        torch.set_num_threads(2)
        sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(2)
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise ValueError("A CUDA GPU with BF16 support is required")
        device = torch.device("cuda:0")
        allocator_limit(device)

        _, _, checkpoint, result, bundle = frozen_source(args.flow.resolve())
        manifest_path = root / "development" / "manifest.json"
        contract = dict(
            joint17_checkpoint_sha256=result["checkpoint_sha256"],
            proposal_model=PROPOSER, proposal_checkpoint_sha256=views.digest(checkpoint_path(root, PROPOSER)),
            development_sha256=views.digest(manifest_path), seed=SEED,
            assisted_clicks=CLICKS, baseline_click_radius_mm=RADIUS_MM,
            runner_sha256=views.digest(Path(__file__)),
        )
        receipt_path = output / "validation.json"
        if args.stage == "validate" and receipt_path.exists():
            receipt = read(receipt_path)
            if not (receipt["complete"] and receipt["contract"] == contract and len(receipt["cases"]) == 10):
                raise ValueError("Existing validation does not match the frozen policy and checkpoints")
            print(f"Retained validated cohort at {receipt_path}", flush=True)
            return
        joint17 = load_model(bundle, checkpoint, result, read(checkpoint / "config.json"), device)
        if args.stage == "validate":
            validate(root, output, read(manifest_path), contract, bundle, joint17, device)
        else:
            test(root, args.test_root.resolve(), output, contract, bundle, joint17, device)


if __name__ == "__main__":
    main()
