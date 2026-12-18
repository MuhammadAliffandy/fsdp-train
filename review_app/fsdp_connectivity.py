"""Geometric FSDP repair shared by validation and the 3D review viewer."""
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree


FSDP = (1, 9)
CONNECTED = np.ones((3, 3, 3), dtype=bool)
MAX_ENDPOINT_DISTANCE_MM = 2.0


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
