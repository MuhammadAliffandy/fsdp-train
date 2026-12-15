#!/usr/bin/env python3
"""Evaluate a frozen Joint17 checkpoint on the test cohort and optionally audit train fit."""
import argparse
from collections import defaultdict
import csv
import fcntl
from pathlib import Path

import numpy as np
import torch

import physical_fsdp as physical
import sam_other_parts_data as views
from audit_sam_fsdp_merge import load_model
from audit_test_ground_truth import test_records
from evaluate_sam_parts_test import check_view_coverage, load_case, mapping_at, verify_case_mapping
from fsdp_research_metrics import surface_metrics
from fsdp_research_model import run_sample
from run_sam_fsdp_flow import completed_arm
from sam_parts_test_cache import atomic_json, checked_path, read
from train_fsdp_research import allocator_limit
from train_sam_all_parts import binary_metrics
from train_sam_fsdp_flow import verify_plan


def frozen_source(flow_dir):
    plan_path = flow_dir / "plan.json"
    plan, flow = read(plan_path), read(flow_dir / "summary.json")
    if not flow["complete"] or flow["test_images_read"] or flow["plan_sha256"] != views.digest(plan_path):
        raise ValueError("Expected the completed validation-selected Joint17 flow")
    checkpoint = Path(flow["selected_directory"]).resolve()
    if flow["selected_arm"] == "source_joint17" or checkpoint != (flow_dir / "arms" / flow["selected_arm"]).resolve():
        raise ValueError("Expected a selected Joint17 workflow arm")
    result = completed_arm(checkpoint, plan_path)
    if result["checkpoint_sha256"] != flow["selected_checkpoint_sha256"]:
        raise ValueError("Selected checkpoint checksum differs")
    return plan, flow, checkpoint, result, verify_plan(plan)


def test_cases(previous_test, plan):
    summary = read(previous_test / "summary.json")
    if not summary["complete"] or summary["test_patients"] != 20:
        raise ValueError("Expected the original complete 20-patient test run")
    inputs = read(previous_test / "inputs.json")
    indexed = {entry["case"]: entry for entry in inputs}
    records = test_records(read(Path(plan["sources"]["manifest"]["path"])))
    if len(inputs) != 20 or set(indexed) != {f"test_{i:02d}" for i in range(1, 21)}:
        raise ValueError("Prior test input set differs from frozen membership")
    return [(f"test_{i:02d}", str(record["patient_id"]), record, indexed[f"test_{i:02d}"])
            for i, record in enumerate(records, 1)]


def load_test(record, entry, mapping):
    paths = entry["paths"]
    for key, value in paths.items():
        if views.digest(Path(value)) != entry["sha256"][key]:
            raise ValueError(f"Original test {key} changed: {entry['case']}")
    if Path(paths["ct"]).name != f"{record['patient_id']}.nii.gz":
        # Raw source fallback may carry a different suffix or a source naming convention.
        if Path(paths["ct"]).name != Path(record["source_image"]).name:
            raise ValueError(f"Original test CT ID differs: {entry['case']}")
    ct, case = load_case(record, entry["case"], paths)
    verify_case_mapping(mapping_at(Path(paths["color_table"])), mapping,
                        case["native_target"], entry["case"])
    return ct, case


def infer(model, case, labels, sample_for, device, progress):
    prediction = np.zeros(case["native_target"].shape, np.uint8)
    best = np.zeros(prediction.shape, np.float32)
    coverage = []
    for label in labels:
        progress("preparing_class", label=label)
        sample = sample_for(label)
        if sample["case"] != case["case"] or sample["class_id"] != label:
            raise ValueError("Class view identity differs")
        coverage.append(check_view_coverage(sample, allow_partial=True))
        native_count = int(np.count_nonzero(case["native_target"] == label))
        if coverage[-1]["full_target_voxels"] != native_count:
            raise ValueError("Native scoring target lost voxels")
        progress("class_inference", label=label)
        seed = 2026 + int(case["case"].split("_")[-1]) * 100 + label
        with torch.inference_mode():
            _, outputs = run_sample(model(), sample, device, seed)
        restored = physical.restore_logits(outputs[5]["refined"][0, 0].float().cpu().numpy(), sample)
        native = physical.xyz(physical.resample(physical.image_xyz(restored, sample["native"]),
                                                case["native"], physical.sitk.sitkLinear, -30.))
        if not np.isfinite(native).all():
            raise ValueError("Nonfinite native logits")
        take = native > best
        prediction[take], best[take] = label, native[take]
        del native, sample, outputs, restored, take
    return prediction, coverage


def score(case, prediction, labels, mapping):
    truth, spacing = case["native_target"], case["native"]["spacing"]
    rows = [dict(label=label, name=mapping[str(label)],
                 **binary_metrics(truth == label, prediction == label, spacing, surface_metrics))
            for label in labels]
    fsdp_truth = np.isin(truth, (1, 9))
    fsdp_score = (binary_metrics(fsdp_truth, np.isin(prediction, (1, 9)), spacing, surface_metrics)
                  if fsdp_truth.any() else None)

    def mean_metrics(classes):
        return {key: float(np.mean([row[key] for row in classes])) if classes else None
                for key in ("volume_dice", "surface_dice_0_5mm", "surface_dice_1mm")}

    return dict(classes=rows, fsdp_bilateral=fsdp_score, all_labels=mean_metrics(rows),
                non_fsdp=mean_metrics([row for row in rows if row["label"] not in (1, 9)]))


def save_csv(path, rows):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def split_summary(destination, split, patients, contract):
    fields = ("volume_dice", "surface_dice_0_5mm", "surface_dice_1mm")
    def average(values):
        scores = [value for value in values if value is not None]
        return float(np.mean(scores)) if scores else None

    groups = {name: {key: average(p["metrics"][name][key] for p in patients)
                     for key in fields} for name in ("all_labels", "non_fsdp")}
    groups["fsdp_bilateral"] = {key: average((p["metrics"]["fsdp_bilateral"] or {}).get(key)
                                            for p in patients) for key in fields}
    patient_rows = []
    class_rows = []
    for patient in patients:
        ids = dict(case=patient["case"], original_ct_id=patient["source_id"])
        patient_rows.append(dict(**ids, gt_structures=len(patient["gt_labels"]),
                                 predicted_structures=len(patient["predicted_labels"]),
                                 missing_labels=" ".join(map(str, patient["missing_labels"])),
                                 **{f"{group}_{key}": (patient["metrics"][group] or {}).get(key)
                                    for group in groups for key in fields}))
        class_rows.extend(dict(**ids, **row) for row in patient["metrics"]["classes"])
    save_csv(destination / "patients.csv", patient_rows)
    save_csv(destination / "case_classes.csv", class_rows)
    report = dict(complete=True, split=split, patient_count=len(patients), optimizer_updates=0,
                  checkpoint_sha256=contract["checkpoint_sha256"], protocol=contract["protocol"],
                  metrics=groups, gt_pairs=sum(len(p["gt_labels"]) for p in patients),
                  predicted_pairs=sum(len(p["predicted_labels"]) for p in patients))
    atomic_json(destination / "summary.json", report)
    print(report, flush=True)
    return report


def evaluate(args, plan, flow, checkpoint, checkpoint_result, bundle, output):
    previous_inputs = args.previous_test / "inputs.json"
    contract = dict(schema=1, checkpoint_sha256=checkpoint_result["checkpoint_sha256"],
                    plan_sha256=flow["plan_sha256"],
                    evaluator_sha256=views.digest(Path(__file__)),
                    previous_inputs_sha256=views.digest(previous_inputs) if "test" in args.splits else None,
                    splits=args.splits,
                    protocol="GT-present classes, GT-derived ROI and five oracle corrective points per class")
    contract_path = output / "contract.json"
    if contract_path.exists():
        if read(contract_path) != contract:
            raise ValueError("Output provenance changed; use a new output directory")
    else:
        atomic_json(contract_path, contract)

    device = torch.device("cuda:0")
    current_model = None

    def model():
        nonlocal current_model
        if current_model is None:
            if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
                raise ValueError("A CUDA GPU with BF16 support is required")
            allocator_limit(device)
            current_model = load_model(bundle, checkpoint, checkpoint_result,
                                       read(checkpoint / "config.json"), device)
        return current_model

    train_views = defaultdict(dict)
    for view in bundle["entries"]["train"]:
        train_views[view["case"]][view["label"]] = view

    summaries = {}
    for split in args.splits:
        destination = output / split
        destination.mkdir(exist_ok=True)
        jobs = (test_cases(args.previous_test, plan) if split == "test"
                else [(row["case"], row["case"], row, None)
                      for row in bundle["rows"] if row["split"] == "train"])
        patients = []
        for alias, source_id, record, entry in jobs:
            folder = destination / source_id
            folder.mkdir(exist_ok=True)
            patient_file = folder / "summary.json"
            if patient_file.exists():
                patient = read(patient_file)
                if (not patient["complete"] or patient["case"] != alias
                        or patient["source_id"] != source_id or patient["contract"] != contract):
                    raise ValueError(f"Invalid saved patient result: {folder}")
                for filename, digest in patient["artifacts"].items():
                    if views.digest(folder / filename) != digest:
                        raise ValueError(f"Saved volume changed: {folder / filename}")
                print(f"{split}/{alias}: verified saved result", flush=True)
                patients.append(patient)
                continue

            def progress(stage, **details):
                status = dict(complete=False, split=split, case=alias, source_id=source_id,
                              patients_completed=len(patients), expected_patients=len(jobs),
                              stage=stage, **details)
                atomic_json(output / "progress.json", status)
                print(status, flush=True)

            progress("loading_patient")
            if split == "test":
                ct, case = load_test(record, entry, bundle["mapping"])

                def sample_for(label):
                    return views.make_view(case, label, bundle["plans"][str(label)], bundle["normalization"])
            else:
                case_path = Path(record["path"])
                if views.digest(case_path) != record["sha256"]:
                    raise ValueError(f"Training native cache changed: {alias}")
                case = torch.load(case_path, map_location="cpu", weights_only=False)
                if case["case"] != alias:
                    raise ValueError(f"Training native cache identity differs: {alias}")

                def sample_for(label):
                    path = checked_path(Path(plan["cache_dir"]), train_views[alias][label])
                    return torch.load(path, map_location="cpu", weights_only=False)

            labels = sorted(int(label) for label in np.unique(case["native_target"]) if label)
            if not labels or not set(labels) <= set(bundle["labels"]):
                raise ValueError(f"Invalid native labels for {alias}: {labels}")
            prediction, coverage = infer(model, case, labels, sample_for, device, progress)
            progress("scoring_native_volume")
            metrics = score(case, prediction, labels, bundle["mapping"])
            present = sorted(int(label) for label in np.unique(prediction) if label)
            artifacts = {}
            if split == "test":
                for kind, volume in (
                    ("CT", ct),
                    ("GT", physical.image_xyz(case["native_target"], case["native"])),
                    ("Joint17_Prediction", physical.image_xyz(prediction, case["native"])),
                ):
                    filename = f"{source_id}_{kind}.nii.gz"
                    physical.sitk.WriteImage(volume, str(folder / filename), True)
                    artifacts[filename] = views.digest(folder / filename)
                del ct
            patient = dict(complete=True, case=alias, source_id=source_id, contract=contract,
                           artifacts=artifacts, gt_labels=labels, predicted_labels=present,
                           missing_labels=sorted(set(labels) - set(present)),
                           roi_coverage=coverage, metrics=metrics)
            atomic_json(patient_file, patient)
            patients.append(patient)
            print(f"{split}/{alias}: GT {len(labels)}, prediction {len(present)}", flush=True)
            del case, prediction
        summaries[split] = split_summary(destination, split, patients, contract)

    atomic_json(output / "summary.json", dict(complete=True, optimizer_updates=0, splits=summaries))
    atomic_json(output / "progress.json", dict(complete=True, stage="complete"))


def main():
    project = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--flow", type=Path, default=project / "runs/sam_fsdp_flow_v1")
    parser.add_argument("--previous-test", type=Path, default=project / "outputs/private/sam_parts_test_20261202T065727Z_2228936")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--splits", nargs="+", choices=("test", "train"), default=["test"])
    args = parser.parse_args()
    if len(args.splits) != len(set(args.splits)):
        parser.error("Each split may be requested at most once")
    torch.set_num_threads(2)
    physical.sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(2)
    plan, flow, checkpoint, result, bundle = frozen_source(args.flow.resolve())
    output = args.output.resolve()
    for protected in (args.flow, args.previous_test, Path(plan["cache_dir"])):
        if output.is_relative_to(protected.resolve()):
            raise ValueError("Evaluation output must be separate from frozen artifacts")
    output.mkdir(parents=True, exist_ok=True)
    with (output / "evaluation.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        evaluate(args, plan, flow, checkpoint, result, bundle, output)


if __name__ == "__main__":
    main()
