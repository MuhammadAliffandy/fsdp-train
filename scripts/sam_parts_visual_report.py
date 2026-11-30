"""Render registered native CT, GT, prediction and error maps for validation or test cases."""
import html
import json
from pathlib import Path
import re

import numpy as np


def class_name(value):
    if not re.fullmatch(r'[A-Z0-9_]+', value):
        raise ValueError('Unexpected class name in the verified mapping')
    return value


def slice_indices(gt, prediction):
    union = (gt > 0) | (prediction > 0)
    if not union.any():
        raise ValueError('Cannot create a comparison with no reference or prediction')
    return {axis: int(np.argmax(union.sum(axis=tuple(i for i in range(3) if i != axis))))
            for axis in (2, 1, 0)}


def figure(path, raw, gt, prediction, meta, offset, title, metrics, mapping, label=None,
           window=(-1200., 1200.), split='validation'):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    raw, gt, prediction = map(np.asarray, (raw, gt, prediction))
    if raw.shape != gt.shape or gt.shape != prediction.shape:
        raise ValueError('Visual CT, GT and prediction shapes differ')
    if label is not None:
        gt = np.where(gt == label, label, 0)
        prediction = np.where(prediction == label, label, 0)
    chosen = slice_indices(gt, prediction)
    colors = plt.get_cmap('tab20')(np.linspace(0, 1, 20))[:18]
    colors[0, 3] = 0
    fig, axes = plt.subplots(3, 4, figsize=(16, 10.8), facecolor='white')
    for row, axis in enumerate((2, 1, 0)):
        k = chosen[axis]
        planes = [np.take(a, k, axis=axis).T for a in (raw, gt, prediction)]
        ct, reference, predicted = planes
        plane_axes = [i for i in range(3) if i != axis]
        aspect = meta['spacing'][plane_axes[1]] / meta['spacing'][plane_axes[0]]
        support = (reference > 0) | (predicted > 0)
        points = np.argwhere(support)
        margin = np.ceil(5 / np.asarray(meta['spacing'])[plane_axes][::-1]).astype(int)
        low = np.maximum(0, points.min(0) - margin)
        high = np.minimum(reference.shape, points.max(0) + margin + 1)
        overlay = np.zeros((*reference.shape, 4), np.float32)
        categories = [((reference > 0) & (reference == predicted), '#25a56a'),
                      ((reference == 0) & (predicted > 0), '#d64b8d'),
                      ((reference > 0) & (predicted == 0), '#32b5da'),
                      ((reference > 0) & (predicted > 0) & (reference != predicted), '#e5b543')]
        from matplotlib.colors import to_rgba
        for selected, color in categories:
            overlay[selected] = to_rgba(color, .72)
        for col, ax in enumerate(axes[row]):
            ax.imshow(ct, cmap='gray', vmin=window[0], vmax=window[1], origin='lower', aspect=aspect)
            if col in (1, 2):
                mask = reference if col == 1 else predicted
                rgba = colors[mask.astype(int)].copy()
                rgba[..., 3] = np.where(mask > 0, .45, 0)
                ax.imshow(rgba, origin='lower', aspect=aspect, interpolation='nearest')
            elif col == 3:
                ax.imshow(overlay, origin='lower', aspect=aspect, interpolation='nearest')
            ax.set_xlim(low[1] - .5, high[1] - .5)
            ax.set_ylim(low[0] - .5, high[0] - .5)
            ax.set_xticks([]); ax.set_yticks([])
            if row == 0:
                ax.set_title(('Native CT', 'CT + ground truth', 'CT + prediction', 'CT + error map')[col], fontsize=13)
            if col == 0:
                ax.set_ylabel(f'Native {"XYZ"[axis]} index {k + int(offset[axis])}', fontsize=11)
    score = f'Volume Dice {100 * metrics["volume_dice"]:.2f}%'
    if metrics.get('surface_dice_1mm') is not None:
        score += f'   Surface Dice @1 mm {100 * metrics["surface_dice_1mm"]:.2f}%'
    fig.suptitle(f'{title}\n{score}', fontsize=17, y=.985)
    error_handles = [Patch(color=c, label=t) for c, t in
                     (('#25a56a', 'Correct foreground'), ('#d64b8d', 'False positive'),
                      ('#32b5da', 'False negative'), ('#e5b543', 'Wrong class'))]
    fig.legend(handles=error_handles, loc='lower center', bbox_to_anchor=(.5, .052), ncol=4, frameon=False, fontsize=10)
    present = sorted(set(np.unique(gt)) | set(np.unique(prediction)))
    present = [int(i) for i in present if i]
    fig.legend(handles=[Patch(color=colors[i], label=mapping[str(i)]) for i in present],
               loc='lower center', bbox_to_anchor=(.5, .021), ncol=8, frameon=False, fontsize=9)
    fig.text(.5, .008,
             f'Assisted {split}: GT ROI + 5 oracle points/structure. FSDP excluded. CT window [{window[0]:g}, {window[1]:g}].\n'
             'Native index planes, without resampling. Each plane uses maximum GT-or-prediction area; display crop adds 5 mm. Full volumes accompany this review.',
             ha='center', fontsize=8)
    fig.subplots_adjust(left=.045, right=.99, top=.90, bottom=.14, hspace=.09, wspace=.035)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def gallery(output, patients, mapping, mean_dice, mean_surface, test_status, split='validation'):
    escape = html.escape
    sections = []
    for patient in patients:
        alias = patient['case']
        cases = ''.join(
            f'<figure><img loading="lazy" src="{escape(row["figure"])}" alt="{escape(alias + " " + row["name"])}">'
            f'<figcaption>{escape(row["name"])}: Volume Dice {100 * row["volume_dice"]:.2f}%, '
            f'Surface Dice @1 mm {100 * row["surface_dice_1mm"]:.2f}%</figcaption></figure>'
            for row in patient['classes'])
        sections.append(f'<section id="{alias}"><h2>{alias}: Volume Dice {100 * patient["volume_dice"]:.2f}%</h2>'
                        f'<img class="overview" src="{escape(patient["overview"])}" alt="{alias} native CT, GT, prediction and errors">'
                        f'<details><summary>All {len(patient["classes"])} annotated structures</summary>{cases}</details>'
                        f'<p>Native 3D files: <a href="volumes/{alias}/ct.nii.gz">CT</a>, '
                        f'<a href="volumes/{alias}/gt_non_fsdp.nii.gz">GT</a>, '
                        f'<a href="volumes/{alias}/prediction_non_fsdp.nii.gz">prediction</a>. '
                        'The images-only archive omits volume files.</p></section>')
    links = ' '.join(f'<a href="#{p["case"]}">{p["case"]}</a>' for p in patients)
    note = ('All 20 frozen test patients are evaluated with the selected validation checkpoint; no test tuning.' if split == 'test' else
            (f'Test set: {test_status["test_patients"]} patients. '
            f'Original GT files available on checked paths: {test_status["original_gt_files"]}. '
            'No test comparisons or test Dice scores were generated.') if test_status else 'Test data were not inspected by this export.')
    markup = f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>SAM-Med3D {split} visual review</title><style>
body{{max-width:1500px;margin:32px auto;padding:0 20px;font:17px/1.5 Arial,sans-serif;color:#18252f;background:white}}
h1,h2{{color:#183f5a}}nav a{{display:inline-block;margin:0 12px 10px 0}}img{{max-width:100%;height:auto}}section{{border-top:1px solid #ccd3d8;margin-top:28px;padding-top:10px}}
summary{{cursor:pointer;font-weight:bold}}figure{{margin:20px 0}}figcaption{{margin-top:4px}}.scope{{padding:12px 0;border-top:1px solid #ccd3d8;border-bottom:1px solid #ccd3d8}}
</style><h1>SAM-Med3D: {split} visual review</h1>
<p>All {len(patients)} {split} patients. Patient-macro Volume Dice <strong>{100 * mean_dice:.2f}%</strong>, Surface Dice @1 mm <strong>{100 * mean_surface:.2f}%</strong>.</p>
<p class="scope">GT-derived ROI and five oracle points per annotated structure. RFSDP/LFSDP excluded. This is assisted {split}, not automatic full-CT localization. Views retain actual native CT intensities. {escape(note)}</p>
<p>All patients and all annotated class views are included. Slice selection uses the maximum GT-or-prediction area, independently of Dice. Inspect the NIfTI volumes for every slice. Colors match across GT and prediction.</p>
<nav>{links}</nav>{''.join(sections)}</html>'''
    (output / 'index.html').write_text(markup, encoding='utf-8')


def test_inventory(manifest, source_root):
    """Existence checks only; never substitute processed binary FSDP masks for full GT."""
    rows = sorted([r for r in manifest['cases'] if r['split'] == 'test'], key=lambda r: r['patient_id'])
    if len(rows) != 20 or {r['patient_id'] for r in rows} != set(manifest['splits']['test']):
        raise ValueError('Expected every patient in the frozen20-patient test split')
    result = []
    for index, row in enumerate(rows, 1):
        def available(role, folder):
            candidates = [Path(row[role]), Path(source_root) / folder / Path(row[role]).name]
            return any(p.is_file() for p in candidates)
        result.append(dict(case=f'test_{index:02d}',ct_available=available('source_image','imagesTr'),
                           original_gt_available=available('source_label','labelsTr')))
    return dict(test_patients=20,ct_files=sum(r['ct_available'] for r in result),
                original_gt_files=sum(r['original_gt_available'] for r in result),
                labels_content_verified=False,test_images_read=False,test_predictions_generated=False,
                note='GT status refers only to original manifest/root paths. Binary processed FSDP labels cannot replace15-class GT.',patients=result)
