"""Physical-space brushes and versioned native-grid draft exports."""

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import tempfile
from uuid import uuid4

import numpy as np
import SimpleITK as sitk


def apply_brush(mask, spacing, centres, label, radius_mm, *, axis=None, erase=False):
    """Paint a disk or sphere without changing any other existing label."""
    points = np.asarray(centres, dtype=int)
    steps = np.asarray(spacing, dtype=float)
    shape = np.array(mask.shape)
    if (mask.ndim != 3 or steps.shape != (3,) or not np.isfinite(steps).all() or (steps <= 0).any()
            or points.ndim != 2 or points.shape[1] != 3 or not len(points)
            or (points < 0).any() or (points >= shape).any() or axis not in (None, 0, 1, 2)
            or label not in range(1, 18) or not 0 < radius_mm <= 10):
        raise ValueError("Invalid brush position, label, or radius")
    radius = np.floor(radius_mm / steps).astype(int)
    if axis is not None:
        radius[axis] = 0
    lower = np.maximum(points.min(axis=0) - radius, 0)
    upper = np.minimum(points.max(axis=0) + radius + 1, shape)
    target = mask[tuple(slice(int(a), int(b)) for a, b in zip(lower, upper))]
    brushed = np.zeros(target.shape, dtype=bool)
    for point in points - lower:
        start = np.maximum(point - radius, 0)
        stop = np.minimum(point + radius + 1, target.shape)
        grid = np.ogrid[tuple(slice(a, b) for a, b in zip(start, stop))]
        nearby = sum(((coord - center) * step) ** 2
                     for coord, center, step in zip(grid, point, steps)) <= radius_mm**2
        brushed[tuple(slice(a, b) for a, b in zip(start, stop))] |= nearby
    selected = brushed & (target == (label if erase else 0))
    coordinates = tuple(part + origin for part, origin in zip(np.where(selected), lower))
    before = mask[coordinates].copy()
    mask[coordinates] = 0 if erase else label
    return coordinates, before


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_draft(root, source, mask, checkpoint, case_id, reviewer):
    """Save a new mask and its lineage together, preserving the original image grid."""
    reviewer = reviewer.strip()
    if not reviewer or not str(case_id).isdigit() or not np.isin(mask, range(18)).all():
        raise ValueError("A reviewer, valid case and integer label mask are required")
    source = Path(source)
    original = sitk.ReadImage(str(source))
    lps = sitk.DICOMOrient(original, "LPS")
    original_lps = sitk.GetArrayFromImage(lps)
    if mask.shape != original_lps.shape:
        raise ValueError("Draft dimensions differ from the saved prediction")
    changed = int(np.count_nonzero(mask != original_lps))
    if not changed:
        raise ValueError("Make at least one mask change before saving")
    image = sitk.GetImageFromArray(mask.astype(np.uint8))
    image.CopyInformation(lps)
    orientation = sitk.DICOMOrientImageFilter_GetOrientationFromDirectionCosines(original.GetDirection())
    image = sitk.DICOMOrient(image, orientation)
    if not image.IsSameImageGeometryAs(original, 1e-5, 1e-5):
        raise ValueError("Could not restore the draft to the original prediction grid")
    now = datetime.now(timezone.utc)
    version = f"{now:%Y%m%dT%H%M%SZ}-{uuid4().hex[:12]}"
    case_folder = Path(root) / str(case_id)
    case_folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    destination = case_folder / version
    with tempfile.TemporaryDirectory(prefix=".draft-", dir=case_folder) as temporary:
        stage = Path(temporary) / version
        stage.mkdir(mode=0o700)
        output = stage / "mask.nii.gz"
        sitk.WriteImage(image, str(output), useCompression=True)
        record = dict(status="draft", created_at=now.isoformat(), case_id=str(case_id),
                      reviewer=reviewer, source_split="test", changed_voxels=changed,
                      source_checkpoint_sha256=checkpoint, source_prediction_sha256=sha256(source),
                      eligible_for_current_benchmark_training=False, mask_sha256=sha256(output))
        (stage / "provenance.json").write_text(json.dumps(record, indent=2) + "\n")
        stage.rename(destination)
    return destination
