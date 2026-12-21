#!/usr/bin/env python3
"""Stage the frozen Joint17 development cohort and, separately, test CT inputs."""
import argparse
import os
from pathlib import Path
import shutil
import tempfile

import numpy as np
import SimpleITK as sitk

from audit_fsdp_connectivity import digest
from sam_other_parts_data import validate_case
from sam_parts_test_cache import atomic_json, read
from score_joint17_comparison import cohort, verified_artifact


DATASET = "Dataset917_Joint17"
TEST_ROOT = Path("outputs/private/joint17_cohort_v1/test")


def write_volume(array, native, path):
    image = sitk.GetImageFromArray(np.asarray(array).transpose(2, 1, 0))
    image.SetSpacing(native["spacing"])
    image.SetOrigin(native["origin"])
    image.SetDirection(native["direction"])
    sitk.WriteImage(image, str(path), useCompression=True)


def development(flow_dir, root):
    import torch
    from train_sam_all_parts import check_cohort

    flow = read(flow_dir / "summary.json")
    plan_path = flow_dir / "plan.json"
    if not flow["complete"] or flow["test_images_read"] or digest(plan_path) != flow["plan_sha256"]:
        raise ValueError("Expected the completed frozen Joint17 development flow")
    source = read(plan_path)["sources"]["cache"]
    catalog = Path(source["path"])
    if digest(catalog) != source["sha256"]:
        raise ValueError("Frozen development cache catalogue changed")
    bundle = read(catalog)
    if not bundle["complete"] or bundle["test_images_read"]:
        raise ValueError("Expected the completed train/validation cache")
    rows = bundle["rows"]
    check_cohort(rows)
    names = {name: int(value) for value, name in bundle["mapping"].items() if int(value) in range(1, 18)}
    keys = {name.upper(): label for name, label in names.items()}
    if (set(keys.values()) != set(range(1, 18)) or "BACKGROUND" in keys
            or keys.get("RFSDP") != 1 or keys.get("LFSDP") != 9):
        raise ValueError("Invalid 17-structure mapping")
    destination = root / "development"
    contract = dict(plan_sha256=flow["plan_sha256"], cache_sha256=source["sha256"])
    if destination.exists():
        frozen = read(destination / "manifest.json")
        if frozen["contract"] != contract:
            raise ValueError("Development split changed. Use a new baseline root.")
        return
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root, prefix=".prepare-") as temporary:
        stage = Path(temporary) / "development"
        for split in ("train", "val"):
            for folder in ("images", "labels"):
                (stage / split / folder).mkdir(parents=True)
        split_ids = {split: [] for split in ("train", "val")}
        train_labels = set()
        for row in sorted(rows, key=lambda entry: entry["case"]):
            alias, split, cached = row["case"], row["split"], Path(row["path"])
            if digest(cached) != row["sha256"]:
                raise ValueError(f"{alias}: native cache checksum differs")
            case = torch.load(cached, map_location="cpu", weights_only=False)
            coverage = [{"label": label, "target_voxels": count} for label, count in row["counts"].items()]
            validate_case(case, split, alias, coverage)
            target = np.asarray(case["native_target"], dtype=np.uint8)
            if split == "train":
                train_labels.update(int(label) for label in np.unique(target) if label)
            write_volume(np.asarray(case["raw_native"], dtype=np.float32), case["native"],
                         stage / split / "images" / f"{alias}_0000.nii.gz")
            write_volume(target, case["native"], stage / split / "labels" / f"{alias}.nii.gz")
            split_ids[split].append(alias)
            print(f"Prepared {alias}", flush=True)
        if train_labels != set(names.values()):
            raise ValueError("Some structures have no training supervision")
        atomic_json(stage / "manifest.json", dict(contract=contract, splits=split_ids,
                    labels={"background": 0, **names}, test_images_read=False))
        stage.rename(destination)


def nnunet_raw(root, phase):
    development_root = root / "development"
    manifest = read(development_root / "manifest.json")
    raw = root / "nnUNet_raw" / DATASET
    cfg = root / "nnUNet_preprocessed" / DATASET
    (raw / "imagesTr").mkdir(parents=True, exist_ok=True)
    (raw / "labelsTr").mkdir(exist_ok=True)
    splits = ("train",) if phase == "plan" else ("train", "val")
    if phase == "plan" and any((raw / "imagesTr").glob("val_*")):
        raise ValueError("Validation is already staged. Reuse the existing training-only plans.")
    if phase == "train" and not (cfg / "nnUNetPlans.json").is_file():
        raise ValueError("Generate training-only nnU-Net plans before adding validation")
    for split in splits:
        for folder, destination in (("images", "imagesTr"), ("labels", "labelsTr")):
            for alias in manifest["splits"][split]:
                suffix = "_0000.nii.gz" if folder == "images" else ".nii.gz"
                path = development_root / split / folder / f"{alias}{suffix}"
                target = raw / destination / path.name
                if target.exists():
                    if not target.samefile(path):
                        raise ValueError(f"Inconsistent nnU-Net input {path.name}")
                else:
                    os.link(path, target)
    atomic_json(raw / "dataset.json", {"channel_names": {"0": "CT"}, "labels": manifest["labels"],
                "numTraining": sum(len(manifest["splits"][split]) for split in splits), "file_ending": ".nii.gz"})
    if phase == "train":
        atomic_json(cfg / "splits_final.json", [manifest["splits"]])


def stage_test(test_root, root):
    summary, rows = cohort(test_root)
    destination = root / "test_images"
    if destination.exists():
        raise FileExistsError("Use the existing frozen test CT directory after verifying its provenance")
    with tempfile.TemporaryDirectory(dir=root, prefix=".test-") as temporary:
        stage = Path(temporary) / "test_images"
        stage.mkdir()
        for row in rows:
            alias, source = row["case"], row["original_ct_id"]
            folder = test_root / source
            provenance = read(folder / "summary.json")
            if (not provenance["complete"] or provenance["case"] != alias
                    or str(provenance["source_id"]) != source
                    or provenance["contract"]["checkpoint_sha256"] != summary["checkpoint_sha256"]):
                raise ValueError(f"{alias}: frozen test CT provenance differs")
            ct = verified_artifact(folder, f"{source}_CT.nii.gz", provenance["artifacts"])
            shutil.copyfile(ct, stage / f"{alias}_0000.nii.gz")
        stage.rename(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("development", "nnunet-plan", "nnunet-train", "test-ct"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--flow", type=Path, default=Path("runs/sam_fsdp_flow_v1"))
    parser.add_argument("--test-root", type=Path, default=TEST_ROOT)
    args = parser.parse_args()
    if args.stage == "development":
        development(args.flow, args.root)
    elif args.stage == "test-ct":
        stage_test(args.test_root, args.root)
    else:
        nnunet_raw(args.root, args.stage.removeprefix("nnunet-"))


if __name__ == "__main__":
    main()
