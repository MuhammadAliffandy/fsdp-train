"""Render registered native CT and masks in 2D and physical-coordinate 3D."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import SimpleITK as sitk
import streamlit as st

from fsdp_connectivity import FSDP, repair


PLANES = {"Axial": 0, "Coronal": 1, "Sagittal": 2}
WINDOWS = {"Wide CT": (-1200, 1200), "Soft tissue": (-160, 240), "Bone": (-450, 1950)}
COLORS = {
    1: "#00D4E8", 2: "#AEC7E8", 3: "#FF7F0E", 4: "#FFBB78", 5: "#2CA02C",
    6: "#98DF8A", 7: "#D62728", 8: "#FF9896", 9: "#7D24BF", 10: "#C5B0D5",
    11: "#8C564B", 12: "#C49C94", 13: "#E377C2", 14: "#F7B6D2", 15: "#7F7F7F",
    16: "#C7C7C7", 17: "#BCBD22",
}
PALETTE = np.zeros((18, 3), np.float32)
for label, color in COLORS.items():
    PALETTE[label] = [int(color[i:i + 2], 16) for i in (1, 3, 5)]


@dataclass(frozen=True)
class Volumes:
    ct: np.ndarray
    gt: np.ndarray
    prediction: np.ndarray
    spacing: tuple
    direction: tuple
    origin: tuple


@st.cache_resource(max_entries=3, ttl=1800, show_spinner="Opening registered CT and masks…")
def load_volumes(paths: tuple[Path, ...], stamps: tuple[int, ...]) -> Volumes:
    ct, gt, prediction = [sitk.ReadImage(str(path)) for path in paths]
    if (ct.GetDimension() != 3 or any(image.GetNumberOfComponentsPerPixel() != 1
                                     for image in (ct, gt, prediction))
            or not all(ct.IsSameImageGeometryAs(mask, 1e-5, 1e-5) for mask in (gt, prediction))):
        raise ValueError("CT, ground truth and prediction must share a native 3D grid.")
    ct, gt, prediction = (sitk.DICOMOrient(image, "LPS") for image in (ct, gt, prediction))
    arrays = tuple(sitk.GetArrayFromImage(image) for image in (ct, gt, prediction))
    for mask in arrays[1:]:
        if not np.isin(np.unique(mask), np.arange(18)).all():
            raise ValueError("Mask contains labels outside the Joint17 label set.")
    for array in arrays:
        array.setflags(write=False)
    return Volumes(*arrays, ct.GetSpacing(), ct.GetDirection(), ct.GetOrigin())


def select_slice(volumes: Volumes, axis: int, labels: tuple[int, ...]) -> int:
    axes = tuple(dim for dim in range(3) if dim != axis)
    counts = np.stack([np.count_nonzero(volumes.prediction == label, axis=axes) for label in labels])
    represented = np.count_nonzero(counts, axis=0)
    if not represented.any():
        truth = np.isin(volumes.gt, labels).sum(axis=axes)
        return int(np.argmax(truth)) if truth.any() else volumes.ct.shape[axis] // 2
    best = np.flatnonzero(represented == represented.max())
    return int(best[np.argmax(counts[:, best].sum(axis=0))])


def slice_panels(volumes: Volumes, axis: int, index: int, labels: tuple[int, ...],
                 window: tuple[int, int], opacity: float, focus: bool, outline: bool):
    ct, gt, pred = (np.take(array, index, axis=axis)
                    for array in (volumes.ct, volumes.gt, volumes.prediction))
    gt, pred = (np.where(np.isin(mask, labels), mask, 0).astype(np.uint8)
                for mask in (gt, pred))
    y_mm, x_mm = np.delete(volumes.spacing[::-1], axis)
    overlay = (gt > 0) | (pred > 0)
    if focus and overlay.any():
        y, x = np.where(overlay)
        mx, my = np.ceil(10 / np.array([x_mm, y_mm])).astype(int)
        # Preserve some context around small structures.
        mx = max(mx, (int(75 / x_mm) - int(np.ptp(x))) // 2)
        my = max(my, (int(75 / y_mm) - int(np.ptp(y))) // 2)
        crop = np.s_[max(0, y.min()-my):y.max()+my+1, max(0, x.min()-mx):x.max()+mx+1]
        ct, gt, pred = ct[crop], gt[crop], pred[crop]
    lower, upper = window
    gray = np.clip((ct.astype(np.float32) - lower) / (upper - lower), 0, 1) * 255
    render = np.repeat(gray[..., None], 3, axis=-1)
    if axis != 0:
        render, gt, pred = render[::-1], gt[::-1], pred[::-1]
    h, w = gt.shape
    scale = 586 / max(w * x_mm, h * y_mm)
    size = (max(1, round(w * x_mm * scale)), max(1, round(h * y_mm * scale)))
    images = []
    for mask in (None, gt, pred):
        ct_image = Image.fromarray(render.astype(np.uint8)).resize(size, Image.Resampling.BILINEAR)
        if mask is not None:
            mask = np.asarray(Image.fromarray(mask).resize(size, Image.Resampling.NEAREST))
            region = mask > 0
            if outline:
                padded = np.pad(mask, 1)
                interior = ((mask == padded[:-2, 1:-1]) & (mask == padded[2:, 1:-1])
                            & (mask == padded[1:-1, :-2]) & (mask == padded[1:-1, 2:]))
                region &= ~interior
            pixels = np.array(ct_image)
            pixels[region] = (1 - opacity) * pixels[region] + opacity * PALETTE[mask[region]]
            ct_image = Image.fromarray(pixels)
        canvas = Image.new("RGB", (620, 620), "#10191D")
        canvas.paste(ct_image, ((620-size[0])//2, (620-size[1])//2))
        left, right, top, bottom = (("R", "L", "A", "P"), ("R", "L", "S", "I"),
                                    ("A", "P", "S", "I"))[axis]
        draw = ImageDraw.Draw(canvas)
        font = ImageFont.load_default(size=17)
        for point, marker in [((11, 310), left), ((609, 310), right),
                              ((310, 10), top), ((310, 610), bottom)]:
            draw.text(point, marker, anchor="mm", font=font, fill="#F3F8F7")
        images.append(canvas)
    present = tuple(int(label) for label in np.unique(pred) if label)
    return images, present


@st.cache_data(max_entries=20, ttl=1800, show_spinner="Building 3D surfaces…")
def surfaces(paths: tuple[Path, ...], stamps: tuple[int, ...], source: str,
             labels: tuple[int, ...]):
    """Use physical millimetres and include boundary voxels when building meshes."""
    volume = load_volumes(paths, stamps)
    masks = volume.prediction if source == "Prediction" else volume.gt
    meshes = []
    for label in labels:
        mesh = mask_mesh(volume, masks == label)
        if mesh is not None:
            meshes.append((label, *mesh))
    return meshes


def mask_mesh(volume, mask):
    from skimage.measure import marching_cubes

    indices = np.nonzero(mask)
    if not indices[0].size:
        return None
    low = np.array([index.min() for index in indices])
    high = [index.max() + 1 for index in indices]
    box = tuple(slice(left, right) for left, right in zip(low, high))
    vertices, faces, _, _ = marching_cubes(np.pad(mask[box], 1).astype(np.uint8), .5)
    return physical_points(volume, vertices + low - 1), faces


@st.cache_data(max_entries=20, ttl=1800, show_spinner="Checking FSDP gaps…")
def gap_repair_surfaces(paths, stamps):
    """Run the audited rule in original XYZ order, then orient the additions for display."""
    volume = load_volumes(paths, stamps)
    image = sitk.ReadImage(str(paths[2]))
    original = sitk.GetArrayFromImage(image).transpose(2, 1, 0)
    repaired = repair(original, image.GetSpacing())
    added = np.where(original == 0, repaired, 0).astype(np.uint8)
    overlay = sitk.GetImageFromArray(added.transpose(2, 1, 0))
    overlay.CopyInformation(image)
    display_mask = sitk.GetArrayFromImage(sitk.DICOMOrient(overlay, "LPS"))
    result = {}
    for side in FSDP:
        mask = display_mask == side
        mesh = mask_mesh(volume, mask)
        if mesh is not None:
            result[side] = (int(mask.sum()), *mesh)
    return result


def physical_points(volume: Volumes, indices: np.ndarray) -> np.ndarray:
    """Transform z/y/x array coordinates to the same LPS millimetres as the masks."""
    xyz = indices[..., ::-1] * np.asarray(volume.spacing)
    direction = np.asarray(volume.direction).reshape(3, 3)
    return np.einsum("...j,ij->...i", xyz, direction) + np.asarray(volume.origin)


@st.cache_data(max_entries=40, ttl=1800, show_spinner=False)
def ct_context_box(paths, stamps, labels):
    volume = load_volumes(paths, stamps)
    marked = np.isin(volume.gt, labels) | np.isin(volume.prediction, labels)
    margin = np.ceil(25 / np.asarray(volume.spacing)[::-1]).astype(int)
    ranges = []
    for axis, length in enumerate(marked.shape):
        active = np.flatnonzero(marked.any(axis=tuple(dim for dim in range(3) if dim != axis)))
        ranges.append((max(0, int(active[0]) - margin[axis]),
                       min(length, int(active[-1]) + margin[axis] + 1)) if active.size else (0, length))
    return tuple(ranges)


def ct_slice_in_3d(volume, axis, index, box):
    dimensions = [dim for dim in range(3) if dim != axis]
    axes = [np.linspace(box[dim][0], box[dim][1] - 1,
                        min(144, box[dim][1] - box[dim][0]), dtype=int)
            for dim in dimensions]
    rows, cols = np.meshgrid(*axes, indexing="ij")
    grid = [rows, cols]
    grid.insert(axis, np.full_like(rows, index))
    points = physical_points(volume, np.stack(grid, axis=-1)).astype(np.float32)
    return points, volume.ct[tuple(grid)].astype(np.float32)


@st.cache_data(max_entries=12, ttl=1800, show_spinner="Building CT anatomy…")
def ct_density_surface(paths, stamps):
    """Build a display mesh across the acquired CT field of view."""
    from skimage.measure import marching_cubes
    from scipy.ndimage import gaussian_filter

    volume = load_volumes(paths, stamps)
    if min(volume.ct.shape) < 2:
        return None
    axes = [np.linspace(0, length - 1, min(length, 225), dtype=int) for length in volume.ct.shape]
    ct = volume.ct[np.ix_(*axes)].astype(np.float32)
    ct = gaussian_filter(np.maximum(ct, -1024), sigma=.5)
    level = 400
    if not ct.min() < level < ct.max():
        return None
    # Reduce rendering cost for noisy scans and keep the CT browsable over the tunnel.
    for step in (2, 3, 4, 6):
        try:
            vertices, faces, _, _ = marching_cubes(ct, level, step_size=step, allow_degenerate=False)
        except (RuntimeError, ValueError):
            continue
        if len(faces) <= 180_000:
            break
    else:
        return None
    native = np.column_stack([
        np.interp(vertices[:, index], np.arange(len(axis)), axis)
        for index, axis in enumerate(axes)
    ])
    return physical_points(volume, native).astype(np.float32), faces
