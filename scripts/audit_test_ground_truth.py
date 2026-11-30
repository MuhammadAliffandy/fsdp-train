#!/usr/bin/env python3
"""Inspect frozen test mask paths and cache catalogs without training or changing inputs."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import SimpleITK as sitk


OTHER_PARTS = set(range(1, 18)) - {1, 9}


def header(path):
    reader = sitk.ImageFileReader()
    reader.SetFileName(str(path))
    reader.ReadImageInformation()
    return reader


def geometry_matches(a, b):
    return a.GetSize() == b.GetSize() and all(
        np.allclose(x, y, atol=tolerance, rtol=0)
        for x, y, tolerance in (
            (a.GetSpacing(), b.GetSpacing(), 1e-5),
            (a.GetOrigin(), b.GetOrigin(), 1e-4),
            (a.GetDirection(), b.GetDirection(), 1e-5)))


def inspect_mask(path, role, record, ct_header):
    result = dict(path=str(path), role=role, exists=path.is_file())
    if not result['exists']:
        result['status'] = 'file_not_found'
        return result
    try:
        image = sitk.ReadImage(str(path))
        values = sitk.GetArrayFromImage(image)
        if image.GetDimension() != 3 or image.GetNumberOfComponentsPerPixel() != 1:
            raise ValueError('Expected scalar 3D annotation')
        if not np.isfinite(values).all() or not np.equal(values, np.floor(values)).all():
            raise ValueError('Nonfinite or noninteger label values')
        labels, counts = np.unique(values, return_counts=True)
        result['label_voxels'] = {str(int(v)): int(n) for v, n in zip(labels, counts)}
        result['geometry_matches_ct'] = geometry_matches(image, ct_header) if ct_header else None
        foreground = int(np.count_nonzero(values))
        result['foreground_voxels'] = foreground
        result['expected_fsdp_voxels'] = int(record['foreground_voxels'])
        if not foreground:
            result['status'] = 'empty_background_mask'
        elif set(labels.tolist()) <= {0, 1}:
            result['status'] = 'binary_only_not_other_parts_gt'
            result['fsdp_count_matches_manifest'] = foreground == int(record['foreground_voxels'])
        elif set(labels.tolist()) <= set(range(18)):
            result['status'] = 'multiclass_candidate'
            result['other_parts_voxels'] = int(np.isin(values, list(OTHER_PARTS)).sum())
            result['fsdp_count_matches_manifest'] = (
                int((values == 1).sum()) == int(record['right_voxels'])
                and int((values == 9).sum()) == int(record['left_voxels']))
            result['mapping_verification_required'] = True
        else:
            result['status'] = 'unexpected_label_ids'
    except Exception as error:
        result.update(status='unreadable_mask', error=str(error))
    return result


def test_records(manifest):
    records = manifest['cases']
    ids = [str(r['patient_id']) for r in records]
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate manifest patient IDs')
    splits = {key: set(map(str, manifest['splits'][key])) for key in ('train', 'val', 'test')}
    if len(splits['test']) != 20 or any(splits[a] & splits[b] for a, b in
                                        (('train', 'val'), ('train', 'test'), ('val', 'test'))):
        raise ValueError('Expected disjoint frozen splits and exactly 20 test patients')
    for split, members in splits.items():
        if {str(r['patient_id']) for r in records if r['split'] == split} != members:
            raise ValueError('Manifest case/split membership differs')
    return sorted((r for r in records if r['split'] == 'test'), key=lambda r: str(r['patient_id']))


def cache_catalogs(project):
    results = []
    # Inspect only preparation metadata, without traversing all run tensor files.
    for path in sorted((project / 'runs').glob('*/preprocessing/prepared.json')):
        try:
            data = json.loads(path.read_text())
            groups = data.get('paths', {})
            if not isinstance(groups, dict):
                continue
            results.append(dict(path=str(path),
                                cached_counts={key: len(value) for key, value in groups.items()
                                               if isinstance(value, list)},
                                test_paths=groups.get('test', [])))
        except (OSError, ValueError) as error:
            results.append(dict(path=str(path), error=str(error)))
    return results


def audit(project, manifest_path, source_root):
    manifest = json.loads(manifest_path.read_text())
    records = test_records(manifest)
    patients = []
    folders = [p for p in source_root.iterdir()
               if p.is_dir() and p.name.lower().startswith(('labels', 'annotations'))] if source_root.is_dir() else []
    for index, record in enumerate(records, 1):
        patient_id = str(record['patient_id'])
        original = Path(record['source_label'])
        image_candidates = [Path(record['source_image']), source_root / 'imagesTr' / Path(record['source_image']).name,
                            manifest_path.parent / 'test/ct_private/imagesTr' / f'{patient_id}.nii.gz']
        ct = next((p for p in image_candidates if p.is_file()), None)
        ct_meta = None
        ct_error = None
        if ct:
            try:
                ct_meta = header(ct)
            except Exception as error:
                ct_error = str(error)
        candidates = [(original, 'original_manifest'), (source_root / 'labelsTr' / original.name, 'original_relocated'),
                      (manifest_path.parent / 'test/ct_private/labelsTr' / f'{patient_id}.nii.gz', 'processed_fsdp_binary')]
        for folder in folders:
            for suffix in ('.nii.gz', '.nii', '-label.nii.gz', '-label.nii'):
                candidate = folder / f'{patient_id}{suffix}'
                if candidate.is_file():
                    candidates.append((candidate, 'annotation_folder_candidate'))
        masks = []; seen = set()
        for path, role in candidates:
            canonical = str(path.resolve())
            if canonical in seen:
                continue
            seen.add(canonical)
            masks.append(inspect_mask(path, role, record, ct_meta))
        patients.append(dict(case=f'test_{index:02d}', patient_id=patient_id,
                             ct_path=str(ct) if ct else None, ct_header_error=ct_error, masks=masks))
    catalogs = cache_catalogs(project)
    return dict(complete=True, purpose='Diagnosis only; no predictions, training, or source modifications',
                counts=manifest.get('counts'), test_patients=len(patients),
                ct_pixel_data_read=False, test_annotation_files_read=True,
                mask_status_counts=dict(Counter(m['status'] for p in patients for m in p['masks'])),
                cache_catalog_scope='runs/*/preprocessing/prepared.json; other locations are not ruled out',
                cache_catalogs=catalogs, patients=patients)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--source-root', type=Path, required=True)
    parser.add_argument('--manifest', type=Path)
    parser.add_argument('--output', type=Path, default=Path('outputs/private/test_gt_setup_audit.json'))
    args = parser.parse_args()
    manifest = args.manifest or args.project / 'data/processed/private/fsdp/manifest.json'
    report = audit(args.project, manifest, args.source_root.expanduser())
    # Require report outputs to stay away from source datasets and existing files.
    output = args.output.resolve()
    if output == manifest.resolve() or output.is_relative_to(args.source_root.expanduser().resolve()):
        raise ValueError('Output must be separate from dataset inputs')
    if output.exists():
        raise FileExistsError('Choose a new --output; existing reports are retained')
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False))
    for patient in report['patients']:
        print(json.dumps(dict(case=patient['case'], ct_header_available=patient['ct_path'] is not None,
                              masks=[dict(role=m['role'], status=m['status'], labels=m.get('label_voxels'),
                                          count_match=m.get('fsdp_count_matches_manifest')) for m in patient['masks']]),
                         allow_nan=False), flush=True)
    print(json.dumps(dict(report=str(output), mask_status_counts=report['mask_status_counts'],
                          cache_catalogs=report['cache_catalogs']), indent=2))


if __name__ == '__main__':
    main()
