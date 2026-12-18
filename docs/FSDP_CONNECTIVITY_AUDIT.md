# FSDP connectivity audit

The client observed apparent breaks in RFSDP and LFSDP in the 3D review.
This CPU-only validation audit measures what happens when the frozen
Joint17 segmentations receive a small geometric gap repair.

The algorithm finds 26-connected fragments separately for RFSDP and LFSDP.
It tries a short voxel path between the closest points of distinct fragments
within a fixed 2 mm endpoint distance on the native grid. Each path must
pass through background. A candidate that intersects a bridge proposed for
the opposite side is discarded. The cutoff is a starting hypothesis for the
audit. The input masks contain discrete labels, so the repair uses geometry
without a prediction probability map. The reference is used for scoring
and plotting.

Run on DGX from the project root after pulling:

```bash
cd ~/raid/Clara/fsdp-train
git pull --ff-only origin main
conda activate fsdp-med3d
audit_dir="outputs/private/fsdp_connectivity_$(date -u +%Y%m%dT%H%M%SZ)"
CUDA_VISIBLE_DEVICES="" python -u scripts/audit_fsdp_connectivity.py \
  --output "$audit_dir"
```

The script uses the selected arm from `runs/sam_fsdp_flow_v1`, confirms
its source hashes and original FSDP confusion counts, and reads the ten
native validation exports. The output folder must be new. It contains:

- `summary.json` with paired validation cohort scores.
- `patients.csv` with per-side and bilateral Volume Dice, Surface Dice
  at 0.5 and 1 mm, component counts, and added true/false voxels.
- Axial CT/reference/original/repaired PNG panels and a proposed native
  multiclass NIfTI per validation patient. Added voxels appear in amber.

Review both the added true/false voxels and the score changes. A bridge
can look continuous in 3D and still follow the wrong anatomy. Model
weights, original predictions, viewer data, and test files are untouched.

## DGX validation result

The operator reported a completed run on ten validation patients with
the fixed 2 mm endpoint distance. The run read no test images and made
zero optimizer updates.

| Bilateral FSDP | Before | After | Change (percentage points) |
| --- | ---: | ---: | ---: |
| Volume Dice | 45.996% | 45.981% | −0.016 |
| Surface Dice at 0.5 mm | 75.806% | 75.837% | +0.031 |
| Surface Dice at 1 mm | 86.074% | 86.160% | +0.086 |

Six cases received additions. Five of the 30 added voxels matched the
reference, while 25 were outside it. RFSDP accounted for 1 true and 3
false additions. LFSDP accounted for 4 true and 22 false additions.
The original prediction remains the default in the viewer. The viewer's
optional experimental mode shows the proposed bridges for visual review.
The before/after overlays remain available for inspecting individual
bridges, including `val_10`, which added ten false-positive voxels.
