#!/usr/bin/env python3
"""Export actual CT and original multiclass GT for all test patients using CPU only."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import tarfile

import numpy as np
import SimpleITK as sitk

from audit_test_ground_truth import test_records, header, geometry_matches


def digest(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def find_file(paths):
    for path in paths:
        if path.is_file():
            return path.resolve()
    raise FileNotFoundError('Missing source: ' + ', '.join(map(str, paths)))


def verify_gt(record, labels):
    if not np.isin(labels, range(18)).all():
        raise ValueError('Original GT must contain integer IDs 0..17')
    if (int((labels == 1).sum()) != record['right_voxels']
            or int((labels == 9).sum()) != record['left_voxels']):
        raise ValueError('FSDP voxel counts differ from frozen test manifest')
    if not np.isin(labels, [i for i in range(1, 18) if i not in (1, 9)]).any():
        raise ValueError('Full multiclass GT required; binary FSDP masks are insufficient')


def render(path, image, labels, case, mapping):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    ct = sitk.GetArrayFromImage(image)
    displayed = np.where(np.isin(labels, [i for i in range(1, 18) if i not in (1, 9)]), labels, 0)
    colors = plt.get_cmap('tab20')(np.arange(18))
    colors[0, 3] = 0
    spacing = np.asarray(image.GetSpacing())[::-1]
    figure, axes = plt.subplots(3, 2, figsize=(11, 12))
    for axis in range(3):
        counts = np.count_nonzero(displayed, axis=tuple(i for i in range(3) if i != axis))
        index = int(np.argmax(counts))
        plane = np.take(ct, index, axis=axis)
        target = np.take(displayed, index, axis=axis)
        remaining = [i for i in range(3) if i != axis]
        aspect = spacing[remaining[0]] / spacing[remaining[1]]
        points = np.argwhere(target > 0)
        margin = np.ceil(5 / spacing[remaining]).astype(int)
        low = np.maximum(0, points.min(0) - margin)
        high = np.minimum(target.shape, points.max(0) + margin + 1)
        rgba = colors[target.astype(int)].copy()
        rgba[..., 3] = np.where(target > 0, .45, 0)
        for column in range(2):
            ax = axes[axis, column]
            ax.imshow(plane, cmap='gray', vmin=-1200, vmax=1200, aspect=aspect, interpolation='nearest')
            if column:
                ax.imshow(rgba, aspect=aspect, interpolation='nearest')
            ax.set_xlim(low[1] - .5, high[1] - .5)
            ax.set_ylim(high[0] - .5, low[0] - .5)
            ax.set_xticks([]); ax.set_yticks([])
            if not axis:
                ax.set_title(('Actual CT', 'CT + ground truth (non-FSDP)')[column])
        axes[axis, 0].set_ylabel(f'Native {"ZYX"[axis]} index {index}')
    present = [int(i) for i in np.unique(displayed) if i]
    figure.legend(handles=[Patch(color=colors[i], label=mapping[str(i)]) for i in present],
                  loc='lower center', ncol=6, frameon=False, fontsize=9)
    figure.suptitle(f'{case}: actual CT and original GT\nPrediction pending; no test score calculated', fontsize=15)
    figure.text(.5, .055, 'Native index planes; largest GT area per axis; 5 mm display margin. '
                'CT window [-1200,1200].\nOriginal whole CT and 17-class GT accompany the volume archive.',
                ha='center', fontsize=9)
    figure.subplots_adjust(top=.92, bottom=.11, hspace=.06, wspace=.04)
    figure.savefig(path, dpi=130)
    plt.close(figure)


def export(args):
    manifest = json.loads(args.manifest.read_text())
    records = test_records(manifest)
    mapping = json.loads((args.run_dir / 'config.json').read_text())['mapping']
    output = args.output.resolve()
    if output.exists() or output.is_relative_to(args.source_root.resolve()):
        raise ValueError('Use a new output directory outside the dataset')
    output.parent.mkdir(parents=True, exist_ok=True)
    inputs = []
    for index, record in enumerate(records, 1):
        key = str(record['patient_id'])
        ct = find_file([args.manifest.parent / 'test/ct_private/imagesTr' / f'{key}.nii.gz',
                        args.source_root / 'imagesTr' / Path(record['source_image']).name])
        gt = find_file([args.source_root / 'labelsTr' / Path(record['source_label']).name,
                       args.source_root / 'labelsTr' / f'{key}.nii.gz'])
        table = args.source_root / 'ColorTable' / f'{key}_ColorTable.csv'
        if not table.is_file():
            raise FileNotFoundError(table)
        inputs.append((f'test_{index:02d}', record, ct, gt, table))
    size = sum(p.stat().st_size for _, _, *paths in inputs for p in paths)
    if shutil.disk_usage(output.parent).free < size + 2 * 2**30:
        raise ValueError(f'Need at least {size / 2**30 + 2:.2f} GiB free to export')
    output.mkdir()
    (output / 'figures').mkdir()
    def save(name, value):
        (output / name).write_text(json.dumps(value, indent=2, allow_nan=False))
    save('progress.json', dict(complete=False, patients_exported=0, gpu_used=False))
    archive = output / 'test_ct_gt_all20.tar'
    partial = output / 'test_ct_gt_all20.tar.partial'
    patients = []
    with tarfile.open(partial, 'w') as bundle:
        for alias, record, ct, gt, table in inputs:
            save('progress.json', dict(complete=False, case=alias, patients_exported=len(patients), gpu_used=False))
            ct_header, gt_header = header(ct), header(gt)
            if (ct_header.GetDimension() != 3 or gt_header.GetDimension() != 3
                    or ct_header.GetNumberOfComponents() != 1 or gt_header.GetNumberOfComponents() != 1
                    or not geometry_matches(ct_header, gt_header)):
                raise ValueError(f'{alias}: scalar native CT/GT geometry mismatch')
            target_image = sitk.ReadImage(str(gt))
            labels = sitk.GetArrayFromImage(target_image)
            verify_gt(record, labels)
            with table.open(encoding='utf-8-sig', newline='') as stream:
                pairs = [(int(r['LabelValue']), r['Name'].strip().upper()) for r in csv.DictReader(stream)]
            actual = dict(pairs)
            if len(actual) != len(pairs) or not set(range(1, 18)) <= actual.keys():
                raise ValueError(f'{alias}: missing/duplicate ColorTable IDs')
            differences = []
            for value in range(1, 18):
                if actual[value] != mapping[str(value)]:
                    if (labels == value).any():
                        raise ValueError(f'{alias}: populated class {value} name mismatch')
                    differences.append(dict(label=value, source_name=actual[value], training_name=mapping[str(value)]))
            entry = dict(case=alias, files={}, unused_class_mapping_differences=differences)
            for role, source in (('ct', ct), ('gt_all17', gt), ('ColorTable', table)):
                suffix = '.csv' if role == 'ColorTable' else ('.nii.gz' if source.name.endswith('.nii.gz') else '.nii')
                relative = f'{alias}/{role}{suffix}'
                checksum = digest(source)
                bundle.add(source, arcname=relative, recursive=False)
                entry['files'][role] = dict(file=relative, sha256=checksum)
            if not args.no_figures:
                path = output / 'figures' / f'{alias}_ct_gt.png'
                render(path, sitk.ReadImage(str(ct)), labels, alias, mapping)
                entry['figure'] = str(path.relative_to(output))
            patients.append(entry)
            print(f'{alias}: CT + original multiclass GT exported ({len(patients)}/20); GPU not used', flush=True)
    save('summary.json', dict(complete=True, test_patients=20, gpu_used=False, optimizer_updates=0,
                             predictions_generated=False, test_scores_calculated=False,
                             geometry='Original CT/GT files preserved byte-for-byte in volume tar', patients=patients))
    (output / 'mapping.json').write_text(json.dumps(mapping, indent=2))
    (output / 'README.txt').write_text('All 20 frozen test patients: actual native CT, original 17-class GT and source ColorTables.\n'
        'Predictions and test Dice are pending. Figures highlight the 15 non-FSDP structures using the training mapping.\n'
        'Original ColorTables are preserved; zero-voxel naming differences are recorded in summary.json.\n')
    with tarfile.open(partial, 'a') as bundle:
        for name in ('summary.json', 'mapping.json', 'README.txt'):
            bundle.add(output / name, arcname=name)
    partial.rename(archive)
    images = output / 'test_ct_gt_images.tar.gz'
    with tarfile.open(images, 'w:gz') as bundle:
        for path in sorted((output / 'figures').glob('*.png')):
            bundle.add(path, arcname=str(path.relative_to(output)))
        for name in ('summary.json', 'mapping.json', 'README.txt'):
            bundle.add(output / name, arcname=name)
    save('progress.json', dict(complete=True, patients_exported=20, gpu_used=False))
    print(json.dumps(dict(complete=True, native_volume_tar=str(archive), images_tar=str(images)), indent=2))


def main():
    project = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root', type=Path, default=Path.home() / 'raid/normal case_86')
    parser.add_argument('--manifest', type=Path, default=project / 'data/processed/private/fsdp/manifest.json')
    parser.add_argument('--run-dir', type=Path, default=project / 'runs/sam_other_parts_20261127T084702Z_384068')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--no-figures', action='store_true')
    args = parser.parse_args()
    existed = args.output.exists()
    try:
        export(args)
    except Exception as error:
        if not existed and args.output.is_dir():
            (args.output / 'failure.json').write_text(json.dumps(dict(complete=False, error=str(error))))
            summary = args.output / 'summary.json'
            if summary.is_file():
                record = json.loads(summary.read_text())
                record['complete'] = False
                summary.write_text(json.dumps(record, indent=2))
        raise


if __name__ == '__main__':
    main()
