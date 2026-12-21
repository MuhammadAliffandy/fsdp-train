#!/usr/bin/env python3
"""Train or predict with one automatic multiclass Joint17 baseline."""
import argparse
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import torch

from audit_fsdp_connectivity import digest
from sam_parts_test_cache import read


MODELS = ("unet3d", "mednext", "swin_unetr")
SPACING = (.5, .5, .75)
PATCH = (96, 96, 96)
SEED = 2026


def build_network(name):
    if name == "mednext":
        from nnunet_mednext.network_architecture.mednextv1.create_mednext_v1 import create_mednext_v1
        return create_mednext_v1(1, 18, "S", kernel_size=3, deep_supervision=False)
    from monai.networks.nets import UNet, SwinUNETR
    if name == "swin_unetr":
        return SwinUNETR(in_channels=1, out_channels=18, feature_size=24, use_checkpoint=True)
    return UNet(spatial_dims=3, in_channels=1, out_channels=18,
                channels=(32, 64, 128, 256, 320), strides=(2, 2, 2, 2), num_res_units=0)


def model_grid(image):
    oriented = sitk.DICOMOrient(image, "LPS")
    extents = (np.asarray(oriented.GetSize()) - 1) * oriented.GetSpacing()
    size = [int(n) for n in np.ceil(extents / SPACING) + 1]
    grid = sitk.Image(size, sitk.sitkFloat32)
    grid.SetOrigin(oriented.GetOrigin())
    grid.SetDirection(oriented.GetDirection())
    grid.SetSpacing(SPACING)
    return grid


def input_array(image, grid):
    resampled = sitk.Resample(image, grid, sitk.Transform(), sitk.sitkLinear, -1000, sitk.sitkFloat32)
    values = sitk.GetArrayFromImage(resampled)
    np.clip(values, -1000, 2000, out=values)
    return (values + 1000) / 1500 - 1


def prepare_training(root, ids):
    import tempfile

    data = root / "development" / "train"
    manifest_hash = digest(root / "development" / "manifest.json")
    cache = root / "patch_data" / manifest_hash[:16]
    cache.mkdir(parents=True, exist_ok=True)
    for alias in ids:
        target = cache / alias
        if target.is_dir():
            continue
        image = sitk.ReadImage(str(data / "images" / f"{alias}_0000.nii.gz"))
        label = sitk.ReadImage(str(data / "labels" / f"{alias}.nii.gz"))
        grid = model_grid(image)
        y = sitk.GetArrayFromImage(sitk.Resample(label, grid, sitk.Transform(), sitk.sitkNearestNeighbor, 0,
                                                sitk.sitkUInt8))
        foreground = np.nonzero(y)
        if not foreground[0].size:
            raise ValueError(f"{alias}: resampling erased training foreground")
        coords = np.column_stack(foreground)
        with tempfile.TemporaryDirectory(dir=cache) as temporary:
            stage = Path(temporary) / alias
            stage.mkdir()
            np.save(stage / "ct.npy", input_array(image, grid))
            np.save(stage / "label.npy", y)
            categories = y[foreground]
            np.savez(stage / "centres.npz", **{
                str(label): coords[categories == label]
                for label in np.unique(categories)
            })
            stage.rename(target)
    return cache


def patch(cache, rng):
    ct = np.load(cache / "ct.npy", mmap_mode="r")
    mask = np.load(cache / "label.npy", mmap_mode="r")
    with np.load(cache / "centres.npz") as positions:
        if rng.random() < .75:
            points = positions[rng.choice(positions.files)]
            center = points[rng.integers(len(points))] + rng.integers(-20, 21, size=3)
        else:
            center = rng.integers(mask.shape)
    start = np.clip(center - np.asarray(PATCH) // 2, 0, np.maximum(0, np.asarray(mask.shape) - PATCH))
    region = tuple(slice(int(i), int(i) + size) for i, size in zip(start, PATCH))
    x, y = ct[region], mask[region]
    pad = tuple((0, target - actual) for target, actual in zip(PATCH, x.shape))
    x = np.pad(x, pad, constant_values=-1)
    y = np.pad(y, pad)
    x = np.clip(x * rng.uniform(.9, 1.1) + rng.uniform(-.1, .1), -1, 1).astype(np.float32)
    return torch.from_numpy(x)[None, None], torch.from_numpy(y)[None, None].long()


@torch.inference_mode()
def predict_mask(model, native, device):
    from monai.inferers import sliding_window_inference

    grid = model_grid(native)
    inputs = torch.from_numpy(input_array(native, grid))[None, None]
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        logits = sliding_window_inference(inputs, PATCH, 1, model, overlap=.5,
                                          mode="gaussian", sw_device=device, device="cpu", cval=-1)
    segmentation = sitk.GetImageFromArray(logits[0].argmax(0).to(torch.uint8).numpy())
    segmentation.CopyInformation(grid)
    return sitk.Resample(segmentation, native, sitk.Transform(), sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)


def validation(model, data, ids, device):
    model.eval()
    patients = []
    for alias in ids:
        native = sitk.ReadImage(str(data / "images" / f"{alias}_0000.nii.gz"))
        truth = sitk.GetArrayFromImage(sitk.ReadImage(str(data / "labels" / f"{alias}.nii.gz")))
        prediction = sitk.GetArrayFromImage(predict_mask(model, native, device))
        scores = []
        for label in np.unique(truth):
            if label:
                gt, pred = truth == label, prediction == label
                scores.append(2 * np.count_nonzero(gt & pred) / (gt.sum() + pred.sum()))
        patients.append(float(np.mean(scores)))
    return float(np.mean(patients))


def checkpoint_path(root, model):
    return root / "models" / model / "training.pth"


def train(root, name, epochs, device):
    from monai.losses import DiceCELoss

    manifest = root / "development" / "manifest.json"
    ids = read(manifest)["splits"]
    contract = dict(model=name, epochs=epochs, development_sha256=digest(manifest),
                    trainer_sha256=digest(Path(__file__)), spacing=SPACING, patch=PATCH, seed=SEED)
    path = checkpoint_path(root, name)
    state = torch.load(path, map_location="cpu", weights_only=True) if path.exists() else None
    if state is not None:
        if state["contract"] != contract:
            raise ValueError("Training configuration changed. Use a separate run root.")
        if state["complete"]:
            print(f"{name}: completed checkpoint already exists", flush=True)
            return
    cache = prepare_training(root, ids["train"])
    torch.manual_seed(SEED)
    model = build_network(name).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-5)
    criterion = DiceCELoss(include_background=False, to_onehot_y=True, softmax=True)
    start, best_score, best, best_epoch = 0, -1., None, 0
    if state is not None:
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        start, best, best_score, best_epoch = (state[key] for key in ("epoch", "best", "best_score", "best_epoch"))
    path.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(start + 1, epochs + 1):
        torch.manual_seed(SEED + epoch)
        rng = np.random.default_rng(SEED + epoch)
        model.train()
        losses = []
        for alias in rng.permutation(ids["train"]):
            x, y = patch(cache / alias, rng)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                loss = criterion(model(x.to(device)).float(), y.to(device))
            if not torch.isfinite(loss):
                raise ValueError(f"{name}: nonfinite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 12.)
            optimizer.step()
            losses.append(loss.item())
        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            score = validation(model, root / "development" / "val", ids["val"], device)
            if score > best_score:
                best_score, best_epoch = score, epoch
                best = {key: param.detach().to("cpu", copy=True) for key, param in model.state_dict().items()}
        temp = path.with_suffix(".tmp")
        torch.save(dict(contract=contract, epoch=epoch, best=best, best_score=best_score, best_epoch=best_epoch,
                        model=model.state_dict(), optimizer=optimizer.state_dict(), complete=epoch == epochs), temp)
        temp.replace(path)
        print(f"{name} epoch {epoch}/{epochs}: loss={np.mean(losses):.4f}, best_val={best_score:.4f} "
              f"(epoch {best_epoch})", flush=True)


def infer(root, name, device):
    state = torch.load(checkpoint_path(root, name), map_location="cpu", weights_only=True)
    contract = state["contract"]
    if (not state["complete"] or contract["model"] != name
            or contract["trainer_sha256"] != digest(Path(__file__))):
        raise ValueError("Expected a completed matching model")
    model = build_network(name).to(device).eval()
    model.load_state_dict(state["best"])
    predictions = root / "predictions" / name
    predictions.mkdir(parents=True, exist_ok=True)
    cases = sorted((root / "test_images").glob("test_*_0000.nii.gz"))
    if [file.name for file in cases] != [f"test_{i:02d}_0000.nii.gz" for i in range(1, 21)]:
        raise ValueError("Expected all 20 test CTs")
    for path in cases:
        alias = path.name.split("_0000")[0]
        destination = predictions / f"{alias}.nii.gz"
        if not destination.exists():
            result = predict_mask(model, sitk.ReadImage(str(path)), device)
            temporary = predictions / f".{alias}.tmp.nii.gz"
            sitk.WriteImage(result, str(temporary), useCompression=True)
            temporary.replace(destination)
        print(f"{name}: {alias}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("train", "predict", "smoke"))
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--epochs", type=int, default=100)
    args = parser.parse_args()
    if args.stage != "smoke" and (args.root is None or args.epochs < 1 or not torch.cuda.is_available()):
        parser.error("Training and inference require a run root, a positive epoch budget, and CUDA")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.stage == "smoke":
        net = build_network(args.model).to(device).eval()
        with torch.no_grad():
            logits = net(torch.zeros((1, 1, 64, 64, 64), device=device))
        if logits.shape != (1, 18, 64, 64, 64) or not torch.isfinite(logits).all():
            raise RuntimeError("Unexpected model output")
        print(f"{args.model} smoke check passed on {device}", flush=True)
    elif args.stage == "train":
        train(args.root, args.model, args.epochs, device)
    else:
        infer(args.root, args.model, device)


if __name__ == "__main__":
    main()
