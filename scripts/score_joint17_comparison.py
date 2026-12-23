#!/usr/bin/env python3
"""Score native-grid Joint17 masks for matched test-cohort model comparisons."""
import argparse
import csv
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import SimpleITK as sitk


MODELS = ("unet3d", "nnunet3d", "mednext", "swin_unetr")
BASELINE_FIELDS = ("volume_dice", "surface_dice_0_5mm", "surface_dice_1mm")
FIELDS = (*BASELINE_FIELDS, "voxel_accuracy", "precision", "recall", "specificity", "iou", "hd95_mm")
COUNT_FIELDS = ("scored_masks", "empty_predictions", "hd95_evaluable_masks")
GROUPS = ("fsdp_bilateral", "non_fsdp", "all_labels")
FSDP = (1, 9)
ASSISTED = "joint17_assisted"
CT_ONLY = "ct_only"
GT_ASSISTED = "ground_truth_roi_and_five_points"


def read_json(path):
    return json.loads(path.read_text())


def verified_artifact(folder, name, artifacts):
    path = folder / name
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != artifacts[name]:
        raise ValueError(f"Frozen test artifact hash differs for {name.rsplit('_', 1)[-1]}")
    return path


def cohort(root):
    summary = read_json(root / "summary.json")
    if not (summary["complete"] and summary["split"] == "test"
            and summary["patient_count"] == 20 and summary["optimizer_updates"] == 0
            and "GT-derived ROI and five oracle corrective points" in summary["protocol"]):
        raise ValueError("Expected the completed Joint17 assisted test export")
    with (root / "patients.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    aliases = {f"test_{index:02d}" for index in range(1, 21)}
    ids = {row["original_ct_id"] for row in rows}
    if len(rows) != 20 or {row["case"] for row in rows} != aliases or len(ids) != 20:
        raise ValueError("Expected the 20 unique frozen test cases")
    if not all(re.fullmatch(r"[0-9]+", patient) for patient in ids):
        raise ValueError("Unexpected test case identifier")
    return summary, sorted(rows, key=lambda row: row["case"])


def read_mask(path, reference=None):
    image = sitk.ReadImage(str(path))
    if (image.GetDimension() != 3 or image.GetNumberOfComponentsPerPixel() != 1
            or (reference is not None and not reference.IsSameImageGeometryAs(image, 1e-5, 1e-5))):
        raise ValueError("Mask must use the original CT grid")
    array = sitk.GetArrayFromImage(image)
    labels = np.unique(array)
    if not np.isin(labels, range(18)).all():
        raise ValueError("Masks must contain integer class IDs 0–17")
    return image, array.transpose(2, 1, 0), tuple(int(label) for label in labels if label)


def aggregate(rows):
    result = {}
    for field in FIELDS:
        defined = [row[field] for row in rows if row[field] is not None]
        result[field] = float(np.mean(defined)) if defined else None
    for field in COUNT_FIELDS:
        result[field] = sum(row[field] for row in rows)
    return result


def compare_masks(truth, prediction, spacing, labels, surface_function):
    def score(gt, pred):
        gt_indices, pred_indices = np.flatnonzero(gt), np.flatnonzero(pred)
        positives, predicted_positives = int(gt_indices.size), int(pred_indices.size)
        tp = int((gt & pred).sum())
        fp, fn = predicted_positives - tp, positives - tp
        tn = gt.size - tp - fp - fn
        surface = surface_function(pred_indices, gt_indices, truth.shape, spacing)
        return dict(
            volume_dice=2 * tp / (positives + predicted_positives),
            surface_dice_0_5mm=surface["surface_dice_0_5mm"], surface_dice_1mm=surface["surface_dice_1mm"],
            voxel_accuracy=(tp + tn) / gt.size, precision=tp / predicted_positives if predicted_positives else 0.,
            recall=tp / positives, specificity=tn / (tn + fp) if tn + fp else None,
            iou=tp / (tp + fp + fn), hd95_mm=surface["hd95_mm"],
            scored_masks=1, empty_predictions=int(predicted_positives == 0),
            hd95_evaluable_masks=int(surface["hd95_mm"] is not None), tp=tp, fp=fp, fn=fn, tn=tn,
        )

    by_label = {label: score(truth == label, prediction == label) for label in labels}
    fsdp = np.isin(truth, FSDP)
    groups = {}
    for group, rows in (
        ("fsdp_bilateral", [score(fsdp, np.isin(prediction, FSDP))] if fsdp.any() else []),
        ("non_fsdp", [row for label, row in by_label.items() if label not in FSDP]),
        ("all_labels", list(by_label.values())),
    ):
        groups[group] = aggregate(rows) if rows else None
    return groups, by_label


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def prediction_sets(predictions_root, matched_root):
    automatic = [(model, CT_ONLY, predictions_root / model) for model in MODELS]
    if matched_root is None:
        return [*automatic, (ASSISTED, GT_ASSISTED, None)]
    automatic.append(("joint17", CT_ONLY, matched_root / CT_ONLY / "joint17"))
    assisted = [(model, GT_ASSISTED, matched_root / "gt_assisted" / model) for model in MODELS]
    return [*automatic, *assisted, ("joint17", GT_ASSISTED, None)]


def reproduce_baselines(model_rows, historical):
    if not (historical["complete"] and historical["split"] == "test"
            and historical["patients"] == 20 and historical["optimizer_updates"] == 0):
        raise ValueError("Expected the completed CT-only baseline reference")
    originals = {(row["model"], row["group"]): row for row in historical["results"]
                 if row["protocol"] == CT_ONLY and row["model"] in MODELS}
    if set(originals) != {(model, group) for model in MODELS for group in GROUPS}:
        raise ValueError("Historical CT-only baseline coverage differs")
    for row in model_rows:
        if row["protocol"] != CT_ONLY or row["model"] not in MODELS:
            continue
        original = originals[(row["model"], row["group"])]
        if row["patients"] != original["patients"] or any(
            row[field] != original[field]
            and (row[field] is None or original[field] is None
                 or not np.isclose(row[field], original[field], atol=1e-6, rtol=0))
            for field in (*FIELDS, *COUNT_FIELDS)
        ):
            raise ValueError(f"Historical CT-only scores differ for {row['model']}/{row['group']}")


def evaluate(test_root, predictions_root, output, surface_function, *,
             matched_root=None, baseline_reference=None):
    if (matched_root is None) != (baseline_reference is None):
        raise ValueError("Matched scoring requires both the new masks and the historical baseline report")
    benchmark, cases = cohort(test_root)
    runs = prediction_sets(predictions_root, matched_root)
    expected = {f"{row['case']}.nii.gz" for row in cases}
    for model, protocol, mask_dir in runs:
        if mask_dir is not None and {path.name for path in mask_dir.glob("*.nii.gz")} != expected:
            raise ValueError(f"{model}/{protocol}: expected exactly 20 masks named test_01 through test_20")
    patient_rows, class_rows = [], []
    for record in cases:
        case, source = record["case"], record["original_ct_id"]
        folder = test_root / source
        provenance = read_json(folder / "summary.json")
        if not (provenance["complete"] and provenance["case"] == case
                and str(provenance["source_id"]) == source
                and provenance["contract"]["checkpoint_sha256"] == benchmark["checkpoint_sha256"]):
            raise ValueError(f"{case}: test reference provenance differs")
        artifacts = provenance["artifacts"]
        gt_file = verified_artifact(folder, f"{source}_GT.nii.gz", artifacts)
        assisted_file = verified_artifact(folder, f"{source}_Joint17_Prediction.nii.gz", artifacts)
        reference, truth, gt_labels = read_mask(gt_file)
        ct = sitk.ImageFileReader()
        ct.SetFileName(str(folder / f"{source}_CT.nii.gz"))
        ct.ReadImageInformation()
        if not (reference.GetSize() == ct.GetSize()
                and all(np.allclose(getattr(reference, key)(), getattr(ct, key)(), atol=1e-5, rtol=0)
                        for key in ("GetSpacing", "GetOrigin", "GetDirection"))):
            raise ValueError(f"{case}: reference and CT geometry differ")
        if not gt_labels or list(gt_labels) != provenance["gt_labels"]:
            raise ValueError(f"{case}: test reference labels differ")
        for model, protocol, mask_dir in runs:
            path = assisted_file if mask_dir is None else mask_dir / f"{case}.nii.gz"
            try:
                _, prediction, predicted_labels = read_mask(path, reference)
                groups, by_label = compare_masks(truth, prediction, reference.GetSpacing(), gt_labels, surface_function)
            except (ValueError, RuntimeError) as exc:
                raise ValueError(f"{case}/{model}: failed native-grid scoring") from exc
            extra = " ".join(map(str, sorted(set(predicted_labels) - set(gt_labels))))
            for group, metrics in groups.items():
                if metrics is not None:
                    patient_rows.append(dict(model=model, protocol=protocol, case=case, group=group,
                                             labels_predicted_without_reference=extra, **metrics))
            class_rows.extend(dict(model=model, protocol=protocol, case=case, label=label, **metrics)
                              for label, metrics in by_label.items())
        print(f"{case}: {len(runs)} prediction sets scored", flush=True)
    model_rows = []
    for model, protocol, mask_dir in runs:
        for group in GROUPS:
            rows = [row for row in patient_rows if row["model"] == model
                    and row["protocol"] == protocol and row["group"] == group]
            if not rows:
                raise ValueError(f"No evaluable cases for {model}/{group}")
            average = aggregate(rows)
            if mask_dir is None and any(not np.isclose(average[field], benchmark["metrics"][group][field], atol=1e-6, rtol=0)
                                         for field in BASELINE_FIELDS):
                raise ValueError(f"Assisted reference metrics do not reproduce in {group}")
            model_rows.append(dict(model=model, protocol=protocol, group=group,
                                   patients=len(rows), **average))
    if baseline_reference is not None:
        reproduce_baselines(model_rows, baseline_reference)
    output.mkdir(parents=True, exist_ok=False)
    write_csv(output / "comparison.csv", model_rows)
    if matched_root is not None:
        write_csv(output / "ct_only.csv", [row for row in model_rows if row["protocol"] == CT_ONLY])
        write_csv(output / "gt_assisted.csv", [row for row in model_rows if row["protocol"] == GT_ASSISTED])
    write_csv(output / "per_patient.csv", patient_rows)
    write_csv(output / "per_structure.csv", class_rows)
    (output / "summary.json").write_text(json.dumps({
        "complete": True, "split": "test", "patients": len(cases), "optimizer_updates": 0,
        "joint17_checkpoint_sha256": benchmark["checkpoint_sha256"], "results": model_rows,
    }, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-root", type=Path, default=Path("outputs/private/joint17_cohort_v1/test"))
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    from fsdp_research_metrics import surface_metrics

    evaluate(args.test_root, args.predictions, args.output, surface_metrics)


if __name__ == "__main__":
    main()
