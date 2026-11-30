#!/usr/bin/env python3
"""Evaluate the frozen SAM non-FSDP checkpoint on all 20 original test patients."""
import argparse
import csv
from datetime import datetime, timezone
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import tarfile
import time
from types import SimpleNamespace

import numpy as np
import SimpleITK as sitk
import torch

from audit_test_ground_truth import test_records, geometry_matches
import physical_fsdp as physical
import sam_other_parts_data as views
import sam_parts_visual_report as plots


def read(path):
    return json.loads(Path(path).read_text())


def record_stage(output, stage, **detail):
    record = dict(complete=False, stage=stage, updated_utc=datetime.now(timezone.utc).isoformat(),
                  test_images_read=True, optimizer_updates=0, **detail)
    temporary = output / 'progress.json.tmp'
    physical.save(temporary, record)
    temporary.replace(output / 'progress.json')
    print(json.dumps(record), flush=True)


def mapping_at(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    pairs = [(int(r['LabelValue']), r['Name'].strip().upper()) for r in rows]
    if len({k for k, _ in pairs}) != len(pairs):
        raise ValueError('Duplicate ColorTable IDs')
    mapping = dict(pairs)
    if not set(range(1, 18)) <= set(mapping):
        raise ValueError('ColorTable does not define all 17 structures')
    return {'0': 'BACKGROUND', **{str(k): mapping[k] for k in range(1, 18)}}


def first_file(paths):
    found = next((p for p in paths if p.is_file()), None)
    if found is None:
        raise FileNotFoundError('Missing input; checked ' + ', '.join(map(str, paths)))
    return found.resolve()


def verify_case_mapping(actual, expected, target, alias):
    differences = []
    for label in map(str, range(1, 18)):
        if actual[label] == expected[label]:
            continue
        count = int(np.count_nonzero(target == int(label)))
        if count:
            raise ValueError(f'{alias}: annotated class {label} has {count} voxels but ColorTable '
                             f'name {actual[label]!r} differs from training {expected[label]!r}; '
                             'annotation review required')
        differences.append(dict(label=int(label), source_name=actual[label],
                                training_name=expected[label], target_voxels=count))
    return differences


def load_case(record, alias, paths):
    image = sitk.ReadImage(paths['ct'])
    target_image = sitk.ReadImage(paths['gt'])
    if (image.GetDimension() != 3 or target_image.GetDimension() != 3
            or image.GetNumberOfComponentsPerPixel() != 1 or target_image.GetNumberOfComponentsPerPixel() != 1
            or not geometry_matches(image, target_image)):
        raise ValueError(f'{alias}: native CT/GT geometry differs')
    raw, target = physical.xyz(image), physical.xyz(target_image)
    if not np.isfinite(raw).all() or float(raw.std()) < 1e-5:
        raise ValueError(f'{alias}: nonfinite or constant CT')
    if np.isin(raw, range(18)).all():
        raise ValueError(f'{alias}: CT appears to be a label map')
    if not np.isfinite(target).all() or not np.isin(target, range(18)).all():
        raise ValueError(f'{alias}: GT must have integer labels 0..17')
    if int((target == 1).sum()) != record['right_voxels'] or int((target == 9).sum()) != record['left_voxels']:
        raise ValueError(f'{alias}: original FSDP counts differ from frozen manifest')
    if not np.isin(target, views.LABELS).any():
        raise ValueError(f'{alias}: no annotated non-FSDP structures; no patient may be silently omitted')
    return image, dict(case=alias, raw_native=raw, native_target=target.astype(np.uint8),
                      native=physical.geometry(image))


def frozen_inputs(args):
    run = args.run_dir.resolve()
    config, summary = read(run / 'config.json'), read(run / 'summary.json')
    if (not summary['complete'] or summary['test_images_read'] or tuple(config['labels']) != views.LABELS
            or config['threshold_fixed'] != .5 or config['oracle_clicks_per_present_class'] != 5):
        raise ValueError('Expected completed validation-selected SAM15-class/5-point checkpoint at threshold0.5')
    if views.digest(run / 'model_best.pth') != summary['checkpoint_sha256']:
        raise ValueError('Selected validation checkpoint changed')
    if views.digest(args.audit) != config['audit_sha256']:
        raise ValueError('Training preparation audit changed')
    proof = read(args.audit)
    if not proof['ready'] or proof['test_images_read'] or proof['mapping'] != config['mapping']:
        raise ValueError('Training cache proof or mapping differs')
    if views.digest(args.manifest) != proof['manifest_sha256']:
        raise ValueError('Frozen cohort manifest changed')
    for name, digest in config['code_sha256'].items():
        if views.digest(Path(__file__).with_name(name)) != digest:
            raise ValueError('Frozen SAM implementation changed: ' + name)
    source = Path(proof['source_run'])
    if views.digest(source / 'config.json') != proof['source_config_sha256']:
        raise ValueError('SAM architecture/source configuration changed')
    source_config = read(source / 'config.json')
    from train_fsdp_research import inspect_source_code
    from sam_refine_data import source_hashes
    inspect_source_code(source_config['code_sha256'])
    if any(importlib.metadata.version(k) != v for k, v in source_config['versions'].items()):
        raise ValueError('Use the original SAM source environment versions')
    foundation_path = Path(source_config['foundation']['run']) / 'config.json'
    if views.digest(foundation_path) != source_config['foundation']['config_sha256']:
        raise ValueError('Foundation configuration changed')
    if source_hashes(Path(source_config['parameters']['sam_dir'])) != read(foundation_path)['sam_source_sha256']:
        raise ValueError('Official SAM implementation changed')
    manifest = read(args.manifest)
    records = test_records(manifest)
    return config, summary, proof, source_config, records


def inspect_inputs(args, records, mapping):
    inputs = []
    for index, record in enumerate(records, 1):
        alias = f'test_{index:02d}'
        key = str(record['patient_id'])
        # Existing processed CT retains native intensities/geometry; GT is always original multiclass data.
        ct = first_file([args.manifest.parent / 'test/ct_private/imagesTr' / f'{key}.nii.gz',
                         args.source_root / 'imagesTr' / Path(record['source_image']).name])
        gt = first_file([args.source_root / 'labelsTr' / Path(record['source_label']).name,
                         args.source_root / 'labelsTr' / f'{key}.nii.gz',
                         args.source_root / 'labelsTr' / f'{key}-label.nii'])
        table = args.source_root / 'ColorTable' / f'{key}_ColorTable.csv'
        actual_mapping = mapping_at(table)
        paths = dict(ct=str(ct), gt=str(gt), color_table=str(table.resolve()))
        image, case = load_case(record, alias, paths)
        differences = verify_case_mapping(actual_mapping, mapping, case['native_target'], alias)
        entry = dict(case=alias, paths=paths,
                     unused_class_mapping_differences=differences,
                     sha256={k: views.digest(Path(v)) for k, v in paths.items()},
                     class_voxels={str(k): int((case['native_target'] == k).sum()) for k in views.LABELS})
        inputs.append(entry)
        if differences:
            print(f'{alias}: unannotated class naming differences recorded: '
                  f'{json.dumps(differences)}; original ColorTable retained', flush=True)
        print(f'{alias}: original multiclass GT, native CT geometry and class mapping verified', flush=True)
        del image, case
    return inputs


def move_model(model, device, staged=False, pause_seconds=0., progress=None):
    if not staged:
        return model.to(device)
    # Children move first so a parent's .to() only transfers its own remaining tensors.
    pending = [(name, module) for name, module in reversed(list(model.named_modules()))
               if any(t.device != device for t in
                      (*module.parameters(recurse=False), *module.buffers(recurse=False)))]
    for index, (name, module) in enumerate(pending, 1):
        if progress:
            progress('model_module_transfer', module=name or '<root>',
                     modules_completed=index - 1, modules_total=len(pending))
        module.to(device)
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        if progress:
            detail = dict(module=name or '<root>', modules_completed=index, modules_total=len(pending))
            if device.type == 'cuda':
                detail.update(gpu_allocated_mib=torch.cuda.memory_allocated(device) / 2**20,
                              gpu_reserved_mib=torch.cuda.memory_reserved(device) / 2**20)
            progress('model_module_ready', **detail)
        if index < len(pending) and pause_seconds:
            time.sleep(pause_seconds)
    return model


def check_view_coverage(sample, allow_partial=False):
    retention = float(sample['metadata']['target_retention'])
    if not np.isfinite(retention) or not 0 < retention <= 1:
        raise ValueError('Invalid or empty target coverage in frozen field')
    if retention < 1 - 1e-6 and not allow_partial:
        raise ValueError('Frozen field truncates test target; no grid retuning')
    if allow_partial:
        full = int(sample['metadata']['full_target_voxels'])
        if full <= 0 or int(np.asarray(sample['native_target']).sum()) != full:
            raise ValueError('Native scoring patch lost original target voxels')
        return dict(case=sample['case'], label=int(sample['class_id']), target_retention=retention,
                    full_target_voxels=full, target_voxels_outside_detail_field=int(round(full * (1 - retention))))


def compose_prediction(model, case, proof, device, seed, index, progress=None, class_pause_seconds=0.,
                       release_cache=False, sample_loader=None, allow_partial_fov=False, coverage_rows=None):
    from fsdp_research_model import run_sample
    prediction = np.zeros(tuple(case['native']['size']), np.uint8)
    best = np.zeros(prediction.shape, np.float32)
    for label in views.LABELS:
        if not (case['native_target'] == label).any():
            continue
        if progress:
            progress('class_preparation', case=case['case'], label=label)
        sample = (views.make_view(case, label, proof['plans'][str(label)], proof['normalization'])
                  if sample_loader is None else sample_loader(label))
        coverage = check_view_coverage(sample, allow_partial_fov)
        if coverage is not None:
            if coverage['full_target_voxels'] != int((case['native_target'] == label).sum()):
                raise ValueError('Class view target count differs from full native GT')
            if coverage_rows is not None:
                coverage_rows.append(coverage)
            if progress and coverage['target_voxels_outside_detail_field']:
                progress('partial_target_coverage', **coverage)
        with torch.inference_mode():
            if progress:
                progress('class_inference', case=case['case'], label=label)
            _, outputs = run_sample(model, sample, device, seed + index * 100 + label)
        if progress:
            progress('class_native_restore', case=case['case'], label=label)
        restored = physical.restore_logits(outputs[5]['refined'][0, 0].float().cpu().numpy(), sample)
        full = physical.xyz(physical.resample(physical.image_xyz(restored, sample['native']),
                                             case['native'], sitk.sitkLinear, -30.))
        take = full > best
        prediction[take] = label
        best[take] = full[take]
        del sample, outputs, restored, full, take
        if device.type == 'cuda' and release_cache:
            torch.cuda.synchronize(device)
            torch.cuda.empty_cache()
            if progress:
                progress('class_cache_released', case=case['case'], label=label,
                         gpu_allocated_mib=torch.cuda.memory_allocated(device) / 2**20,
                         gpu_reserved_mib=torch.cuda.memory_reserved(device) / 2**20,
                         gpu_peak_allocated_mib=torch.cuda.max_memory_allocated(device) / 2**20)
        if class_pause_seconds:
            if device.type == 'cuda':
                torch.cuda.synchronize(device)
            if progress:
                progress('class_pause', case=case['case'], label=label, seconds=class_pause_seconds)
            time.sleep(class_pause_seconds)
    return prediction


def measure(alias, truth, prediction, mapping, spacing, surface_function=None):
    if surface_function is None:
        from fsdp_research_metrics import surface_metrics
        surface_function = surface_metrics
    rows = []
    for label in views.LABELS:
        gt, pred = truth == label, prediction == label
        g, p = int(gt.sum()), int(pred.sum())
        if not g:
            continue
        tp = int((gt & pred).sum())
        rows.append(dict(case=alias, label=label, name=mapping[str(label)],
                         volume_dice=2 * tp / (g + p), precision=tp / p if p else 0., recall=tp / g,
                         target_voxels=g, predicted_voxels=p, tp=tp, fp=p-tp, fn=g-tp,
                         **surface_function(np.flatnonzero(pred), np.flatnonzero(gt), truth.shape, spacing)))
    if not rows:
        raise ValueError(f'{alias}: no scorable annotated classes')
    return rows


def csv_write(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def evaluate(args):
    torch.set_num_threads(args.cpu_threads)
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(args.cpu_threads)
    execution = dict(cpu_threads=args.cpu_threads, staged_load=args.staged_load,
                     transfer_pause_seconds=args.transfer_pause_seconds,
                     class_pause_seconds=args.class_pause_seconds,
                     release_cache=args.release_cache,
                     allow_partial_fov=args.allow_partial_fov,
                     pytorch_allocator_budget_gib=os.environ.get('FSDP_RESEARCH_GPU_MEMORY_GIB'),
                     device=args.device, precision='CUDA BF16 autocast; FP32 stored weights')
    config, summary, proof, source_config, records = frozen_inputs(args)
    cache = None
    if args.cache_dir is not None:
        from sam_parts_test_cache import contract, validate_cache, load_native, load_sample
        cache = validate_cache(args.cache_dir, contract(config, summary, proof, args.allow_partial_fov), records, verify=False)
        execution.update(cache_dir=str(args.cache_dir.resolve()),
                         cache_manifest_sha256=views.digest(args.cache_dir / 'prepared.json'))
    output = args.output.resolve()
    protected_roots = [args.run_dir.resolve(), args.source_root.resolve(),
                       Path(proof['prepared_path']).resolve().parent.parent]
    if args.cache_dir is not None:
        protected_roots.append(args.cache_dir.resolve())
    for protected in protected_roots:
        if output == protected or output.is_relative_to(protected):
            raise ValueError('Output must be separate from source datasets and trained runs')
    if output.exists():
        raise FileExistsError('Choose a new output directory; prior results are retained')
    output.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(output.parent).free < 12 * 2**30:
        raise ValueError('Need at least12GiBfree for native exports; no input files are removed')
    output.mkdir()
    record_stage(output, 'preflight', execution=execution)
    inputs = inspect_inputs(args, records, config['mapping']) if cache is None else cache['inputs']
    record_stage(output, 'preflight_complete', verified_patients=len(inputs))
    physical.save(output / 'inputs.json', inputs)
    physical.save(output / 'config.json', dict(checkpoint_sha256=summary['checkpoint_sha256'],
        manifest_sha256=proof['manifest_sha256'], training_audit_sha256=config['audit_sha256'],
        protocol='20frozen test patients; GT class ROI/presence +5oracle corrective points;15non-FSDP classes; threshold0.5; no tuning',
        seed=2026, normalization=proof['normalization'], plans=proof['plans'], optimizer_updates=0,
        execution=execution,
        code_sha256={n: views.digest(Path(__file__).with_name(n)) for n in (
            'evaluate_sam_parts_test.py', 'sam_parts_visual_report.py', 'run_sam_parts_test_observed.py',
            'fsdp_signal_provenance.py', 'sam_parts_test_cache.py')}))
    device = torch.device(args.device)
    record_stage(output, 'checking_cuda')
    if device.type != 'cuda' or not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise ValueError('CUDA/BF16 required; CPU preflight passed')
    from train_fsdp_research import allocator_limit
    from train_sam_refine32 import build
    from fsdp_research_model import ResearchModel
    allocator_limit(device)
    parameters = source_config['parameters']
    record_stage(output, 'building_sam')
    model, _ = build(SimpleNamespace(sam_dir=Path(parameters['sam_dir']), checkpoint=Path(parameters['checkpoint'])))
    record_stage(output, 'wrapping_refiner')
    model = ResearchModel.from_foundation(model, 'history')
    record_stage(output, 'loading_checkpoint_cpu')
    checkpoint = torch.load(args.run_dir / 'model_best.pth', map_location='cpu', weights_only=False)
    if checkpoint['config'] != config or checkpoint['epoch'] != summary['best_epoch']:
        raise ValueError('Selected checkpoint metadata differs from frozen validation summary')
    record_stage(output, 'applying_checkpoint')
    model.load_state_dict(checkpoint['model_state_dict'], strict=True)
    del checkpoint
    record_stage(output, 'moving_model_to_gpu')
    model.requires_grad_(False)
    model = move_model(model, device, args.staged_load, args.transfer_pause_seconds,
                       progress=lambda stage, **detail: record_stage(output, stage, **detail)).eval()
    model.amp_dtype = torch.bfloat16
    np.random.seed(2026)
    torch.manual_seed(2026)
    record_stage(output, 'model_ready')
    patients, all_classes, coverage_rows = [], [], []
    for index, (record, entry) in enumerate(zip(records, inputs), 1):
        alias = entry['case']
        record_stage(output, 'case_input_verification', case=alias)
        record_stage(output, 'loading_case', case=alias)
        sample_loader = None
        if cache is None:
            for key, path in entry['paths'].items():
                if views.digest(Path(path)) != entry['sha256'][key]:
                    raise ValueError(f'{alias}: input changed after preflight')
            image, case = load_case(record, alias, entry['paths'])
        else:
            cached_patient = cache['patients'][index - 1]
            image, case = load_native(args.cache_dir, cached_patient)
            sample_loader = lambda label: load_sample(args.cache_dir, cached_patient, label)
        prediction = compose_prediction(model, case, proof, device, 2026, index,
                                        progress=lambda stage, **detail: record_stage(output, stage, **detail),
                                        class_pause_seconds=args.class_pause_seconds,
                                        release_cache=args.release_cache, sample_loader=sample_loader,
                                        allow_partial_fov=args.allow_partial_fov, coverage_rows=coverage_rows)
        truth = np.where(np.isin(case['native_target'], views.LABELS), case['native_target'], 0).astype(np.uint8)
        record_stage(output, 'scoring_case', case=alias)
        rows = measure(alias, truth, prediction, config['mapping'], case['native']['spacing'])
        patient = dict(case=alias, classes=rows, overview=f'figures/{alias}_overview.png')
        for key in ('volume_dice', 'surface_dice_0_5mm', 'surface_dice_1mm'):
            patient[key] = float(np.mean([r[key] for r in rows]))
        if shutil.disk_usage(output).free < 2 * 2**30:
            raise ValueError('Stopping before free disk falls below2GiB; partial results retained')
        folder = output / 'volumes' / alias
        record_stage(output, 'exporting_case', case=alias)
        folder.mkdir(parents=True)
        for name, img in (('ct', image), ('gt_all17', physical.image_xyz(case['native_target'], case['native'])),
                          ('gt_non_fsdp', physical.image_xyz(truth, case['native'])),
                          ('prediction_non_fsdp', physical.image_xyz(prediction, case['native']))):
            path = folder / f'{name}.nii.gz'
            sitk.WriteImage(img, str(path), True)
        plot_args = (case['raw_native'], truth, prediction, case['native'], [0, 0, 0])
        record_stage(output, 'rendering_case', case=alias)
        plots.figure(output / patient['overview'], *plot_args, f'{alias} / non-FSDP structures', patient, config['mapping'], split='test')
        for row in rows:
            row['figure'] = f'figures/{alias}_C{row["label"]:02d}_{plots.class_name(row["name"])}.png'
            plots.figure(output / row['figure'], *plot_args, f'{alias} / {row["name"]}', row,
                         config['mapping'], label=row['label'], split='test')
        patients.append(patient)
        all_classes.extend(rows)
        physical.save(output / 'progress.json', dict(complete=False, stage='test_inference', patients_completed=len(patients),
                      expected_patients=20, optimizer_updates=0, latest_volume_dice=patient['volume_dice']))
        print(f'{alias}: CT/GT/prediction exported; Volume Dice={patient["volume_dice"]:.4%}', flush=True)
        del image, case, truth, prediction, plot_args
    if len(patients) != 20:
        raise ValueError('Every frozen test patient must be evaluated')
    metrics = {key: float(np.mean([p[key] for p in patients]))
               for key in ('volume_dice', 'surface_dice_0_5mm', 'surface_dice_1mm')}
    table = [{k: v for k, v in p.items() if k != 'classes'} for p in patients]
    csv_write(output / 'patients.csv', table)
    csv_write(output / 'case_classes.csv', all_classes)
    if coverage_rows:
        csv_write(output / 'roi_coverage.csv', coverage_rows)
    plots.gallery(output, patients, config['mapping'], metrics['volume_dice'], metrics['surface_dice_1mm'], None, split='test')
    physical.save(output / 'mapping.json', config['mapping'])
    report = dict(complete=True, split='test', test_patients=20, metrics=metrics, patients=patients,
                  roi_coverage=coverage_rows,
                  execution=execution,
                  unused_class_mapping_differences=[dict(case=e['case'], differences=e['unused_class_mapping_differences'])
                                                    for e in inputs if e['unused_class_mapping_differences']],
                  checkpoint_sha256=summary['checkpoint_sha256'], test_images_read=True, optimizer_updates=0,
                  frozen_validation_volume_dice=summary['best_metrics']['volume_dice'],
                  protocol='GTROI/class presence +5oracle points per GT-present class; excludesFSDP1/9; assisted test, not automatic localization',
                  metric_scope='Macro over GT-present classes per patient, then all20patients; absent-class localization not evaluated',
                  presentation_inputs=table)
    physical.save(output / 'summary.json', report)
    archive = output.parent / f'{output.name}_images.tar.gz'
    with tarfile.open(archive, 'w:gz') as bundle:
        for path in sorted(output.rglob('*')):
            relative = path.relative_to(output)
            if path.is_file() and relative.parts[0] not in ('volumes',) and path.name not in ('inputs.json',):
                bundle.add(path, arcname=str(Path(output.name) / relative))
    physical.save(output / 'progress.json', dict(complete=True, patients_completed=20, optimizer_updates=0))
    print(json.dumps(dict(complete=True, metrics=metrics, gallery=str(output / 'index.html'),
                          images_archive=str(archive), native_volumes=str(output / 'volumes')), indent=2), flush=True)


def frozen_parser(description):
    parser = argparse.ArgumentParser(description=description)
    project = Path(__file__).resolve().parents[1]
    parser.add_argument('--run-dir', type=Path, default=project / 'runs/sam_other_parts_20261127T084702Z_384068')
    parser.add_argument('--audit', type=Path, default=project / 'logs/sam_other_parts/sam_other_parts_20261127T084702Z_384068.audit.json')
    parser.add_argument('--manifest', type=Path, default=project / 'data/processed/private/fsdp/manifest.json')
    parser.add_argument('--source-root', type=Path, required=True)
    parser.add_argument('--allow-partial-fov', action='store_true',
                        help='Keep the frozen input field and score all native GT, including missed outside-field voxels')
    return parser


def main():
    parser = frozen_parser(__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--cache-dir', type=Path)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--staged-load', action='store_true')
    parser.add_argument('--release-cache', action='store_true')
    parser.add_argument('--cpu-threads', type=int, choices=range(1, 65), default=4)
    parser.add_argument('--transfer-pause-seconds', type=float, default=0.)
    parser.add_argument('--class-pause-seconds', type=float, default=0.)
    args = parser.parse_args()
    for name in ('transfer_pause_seconds', 'class_pause_seconds'):
        if not np.isfinite(getattr(args, name)) or not 0 <= getattr(args, name) <= 10:
            parser.error(f'--{name.replace("_", "-")} must be between 0 and 10 seconds')
    args.source_root = args.source_root.expanduser().resolve()
    if args.cache_dir is not None:
        args.cache_dir = args.cache_dir.expanduser().resolve()
    existed = args.output.exists()
    try:
        evaluate(args)
    except Exception as error:
        if not existed and args.output.is_dir():
            physical.save(args.output / 'failure.json', dict(complete=False, error=str(error), type=type(error).__name__))
        raise


if __name__ == '__main__':
    main()
