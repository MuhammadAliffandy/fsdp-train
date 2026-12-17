#!/usr/bin/env python3
"""Compare frozen native validation masks with a short-gap FSDP repair."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
import SimpleITK as sitk


FSDP = (1, 9)
CONNECTED = np.ones((3, 3, 3), dtype=bool)
MAX_ENDPOINT_DISTANCE_MM = 2.0
MEASURES = ("volume_dice", "surface_dice_0_5mm", "surface_dice_1mm")


def joined_voxels(side, background, spacing):
    """Try short links between the closest voxel centers of distinct fragments."""
    original, count = ndi.label(side, structure=CONNECTED)
    accepted = np.zeros_like(side)
    if count < 2:
        return accepted
    points = np.argwhere(side & ~ndi.binary_erosion(side, structure=CONNECTED))
    components = original[tuple(points.T)]
    physical = points * spacing
    first, second = cKDTree(physical).query_pairs(MAX_ENDPOINT_DISTANCE_MM, output_type="ndarray").T
    different = components[first] != components[second]
    first, second = first[different], second[different]
    lengths = np.linalg.norm(physical[first] - physical[second], axis=1)
    linked = set()
    for index in np.lexsort((second, first, lengths)):
        a, b = first[index], second[index]
        pair = tuple(sorted((components[a], components[b])))
        if pair in linked:
            continue
        steps = int(np.abs(points[a] - points[b]).max())
        interior = tuple(np.rint(np.linspace(points[a], points[b], steps + 1)[1:-1]).astype(int).T)
        if background[interior].all():
            accepted[interior] = True
            linked.add(pair)
    return accepted


def repair(prediction, spacing):
    """Add only background voxels, rejecting any conflicting candidate in full."""
    if not np.isfinite(spacing).all() or np.any(np.asarray(spacing) <= 0):
        raise ValueError("Invalid native voxel spacing")
    additions = []
    for label in FSDP:
        side = prediction == label
        indices = np.where(side)
        added = np.zeros_like(side)
        if indices[0].size:
            region = tuple(slice(max(0, int(ax.min()) - 1), min(n, int(ax.max()) + 2))
                           for ax, n in zip(indices, prediction.shape))
            added[region] = joined_voxels(side[region], prediction[region] == 0, spacing)
        additions.append(added)
    conflict = additions[0] & additions[1]
    result = prediction.copy()
    for label, added in zip(FSDP, additions):
        if conflict.any():
            regions, _ = ndi.label(added, structure=CONNECTED)
            added &= ~np.isin(regions, np.unique(regions[conflict]))
        result[added] = label
    return result


def digest(path):
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def source_cases(flow_dir):
    def read(path):
        return json.loads(path.read_text())

    flow = read(flow_dir / "summary.json")
    plan_path = flow_dir / "plan.json"
    if not flow["complete"] or flow["test_images_read"] or digest(plan_path) != flow["plan_sha256"]:
        raise ValueError("Expected the completed validation-only Joint17 flow")
    plan = read(plan_path)
    selected = Path(flow["selected_directory"])
    arm = flow["selected_arm"]
    arm_path = selected / "summary.json"
    if (selected.resolve() != (flow_dir / "arms" / arm).resolve()
            or digest(arm_path) != flow["arm_summary_sha256"][arm]):
        raise ValueError("Selected arm summary does not match the frozen flow")
    summary = read(arm_path)
    if not summary["complete"] or summary["checkpoint_sha256"] != flow["selected_checkpoint_sha256"]:
        raise ValueError("Selected checkpoint provenance differs")
    cache = plan["sources"]["cache"]
    cache_path = Path(cache["path"])
    if digest(cache_path) != cache["sha256"]:
        raise ValueError("Prepared cache catalogue changed")
    rows = [row for row in read(cache_path)["rows"] if row["split"] == "val"]
    scores = {row["case"]: row for row in summary["best_metrics"]["patients"]}
    aliases = {f"val_{index:02d}" for index in range(1, 11)}
    if len(rows) != 10 or {row["case"] for row in rows} != aliases or set(scores) != aliases:
        raise ValueError("Expected all ten frozen validation cases")
    return flow, selected, summary, rows, scores


def measure(truth, mask, spacing):
    from fsdp_research_metrics import surface_metrics

    gt = np.flatnonzero(truth)
    pred = np.flatnonzero(mask)
    true_positive = int((truth & mask).sum())
    return dict(
        volume_dice=2 * true_positive / (gt.size + pred.size),
        tp=true_positive, fp=int(pred.size) - true_positive, fn=int(gt.size) - true_positive,
        components=ndi.label(mask, structure=CONNECTED)[1],
        **surface_metrics(pred, gt, truth.shape, spacing),
    )


def write_overlay(path, ct, truth, prediction, repaired, spacing):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    added = prediction != repaired
    focus = added if added.any() else np.isin(truth, FSDP)
    plane = int(focus.sum(axis=(0, 1)).argmax())
    masks = [np.isin(volume[..., plane], FSDP) for volume in (truth, prediction, repaired)]
    points = np.where(np.logical_or.reduce(masks))
    region = tuple(slice(max(0, int(ax.min()) - 15), min(n, int(ax.max()) + 16))
                   for ax, n in zip(points, ct.shape))
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.5), layout="constrained")
    overlays = [None, *masks]
    for axis, title, mask in zip(axes, ("CT", "Reference", "Original prediction", "Gap repair"), overlays):
        axis.imshow(ct[..., plane][region].T, cmap="gray", vmin=-500, vmax=1000,
                    aspect=spacing[1] / spacing[0])
        if mask is not None:
            axis.imshow(np.ma.masked_where(~mask[region].T, mask[region].T),
                        cmap=ListedColormap(["#19bba9"]), alpha=.55, aspect=spacing[1] / spacing[0])
        if title == "Gap repair":
            change = added[..., plane][region].T
            axis.imshow(np.ma.masked_where(~change, change), cmap=ListedColormap(["#ffad32"]),
                        alpha=.95, aspect=spacing[1] / spacing[0])
        axis.set_title(title)
        axis.axis("off")
    fig.suptitle(f"Native axial slice {plane + 1} · amber: added FSDP voxels")
    fig.savefig(path, dpi=140)
    plt.close(fig)


def audit(flow_dir, output):
    import torch

    flow, selected, summary, rows, scores = source_cases(flow_dir)
    output.mkdir(parents=True, exist_ok=False)
    report_rows = []
    for row in sorted(rows, key=lambda item: item["case"]):
        alias = row["case"]
        cache = Path(row["path"])
        prediction_path = selected / "best_exports" / f"{alias}_prediction17.nii.gz"
        if digest(cache) != row["sha256"] or digest(prediction_path) != summary["export_sha256"][prediction_path.name]:
            raise ValueError(f"{alias}: native cache or frozen prediction changed")
        case = torch.load(cache, map_location="cpu", weights_only=False)
        if case["case"] != alias:
            raise ValueError(f"{alias}: unexpected cache identity")
        image = sitk.ReadImage(str(prediction_path))
        truth = np.asarray(case["native_target"])
        prediction = sitk.GetArrayFromImage(image).transpose(2, 1, 0)
        spacing = image.GetSpacing()
        native = case["native"]
        if (truth.shape != prediction.shape or not np.isin(prediction, range(18)).all()
                or not np.allclose(spacing, native["spacing"], atol=1e-5, rtol=0)
                or not np.allclose(image.GetOrigin(), native["origin"], atol=1e-4, rtol=0)
                or not np.allclose(image.GetDirection(), np.ravel(native["direction"]), atol=1e-5, rtol=0)):
            raise ValueError(f"{alias}: invalid native mask geometry or labels")
        spacing = native["spacing"]
        repaired = repair(prediction, spacing)
        for name, codes in (("RFSDP", (1,)), ("LFSDP", (9,)), ("bilateral", FSDP)):
            gt, before, after = (np.isin(volume, codes) for volume in (truth, prediction, repaired))
            if not gt.any():
                raise ValueError(f"{alias}/{name}: expected annotated anatomy")
            baseline = measure(gt, before, spacing)
            reference = (scores[alias]["fsdp"] if name == "bilateral" else
                         next(item for item in scores[alias]["classes"] if item["label"] == codes[0]))
            if any(baseline[key] != reference[key] for key in ("tp", "fp", "fn")):
                raise ValueError(f"{alias}/{name}: baseline confusion counts differ")
            updated = measure(gt, after, spacing)
            report_rows.append(dict(case=alias, group=name,
                **{f"before_{key}": value for key, value in baseline.items()},
                **{f"after_{key}": value for key, value in updated.items()},
                added_tp=updated["tp"] - baseline["tp"], added_fp=updated["fp"] - baseline["fp"]))
        result = sitk.GetImageFromArray(repaired.transpose(2, 1, 0))
        result.CopyInformation(image)
        sitk.WriteImage(result, str(output / f"{alias}_prediction17_repaired.nii.gz"), True)
        write_overlay(output / f"{alias}_comparison.png", case["raw_native"], truth, prediction, repaired, spacing)
        print(f"{alias}: {report_rows[-1]['added_tp']} true and {report_rows[-1]['added_fp']} false added voxels", flush=True)
    with (output / "patients.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(report_rows[0]))
        writer.writeheader()
        writer.writerows(report_rows)
    groups = {}
    for group in ("RFSDP", "LFSDP", "bilateral"):
        subset = [row for row in report_rows if row["group"] == group]
        fields = [f"{phase}_{metric}" for phase in ("before", "after") for metric in MEASURES]
        groups[group] = {field: float(np.mean([row[field] for row in subset])) for field in fields}
        groups[group].update({field: sum(row[field] for row in subset) for field in ("added_tp", "added_fp")})
    report = dict(complete=True, split="val", patients=len(rows), test_images_read=False,
                  optimizer_updates=0, checkpoint_sha256=flow["selected_checkpoint_sha256"],
                  max_endpoint_distance_mm=MAX_ENDPOINT_DISTANCE_MM, groups=groups)
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--flow", type=Path, default=Path("runs/sam_fsdp_flow_v1"))
    parser.add_argument("--output", type=Path, required=True, help="New private audit directory")
    args = parser.parse_args()
    audit(args.flow, args.output)
