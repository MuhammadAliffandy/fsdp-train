#!/usr/bin/env python3
"""Audit FSDP predictions before/after merging frozen 17-class validation masks."""
import argparse
import csv
import json
import os
from pathlib import Path
import shutil
from types import SimpleNamespace

import numpy as np
import torch

import physical_fsdp as physical
import sam_other_parts_data as views
import train_sam_all_parts as experiment
from audit_test_ground_truth import geometry_matches
from sam_parts_test_cache import atomic_json, checked_path


def metrics(gt, pred):
    return experiment.binary_metrics(gt, pred, [1.] * 3, lambda *a: {})


def compare(case, before, binary_sides, after, mapping):
    truth = case['native_target']
    if before.shape != truth.shape or after.shape != truth.shape or not np.isin(after, range(18)).all():
        raise ValueError('Prediction native shape or class IDs differ')
    pre, post, gt = np.isin(before, (1, 9)), np.isin(after, (1, 9)), np.isin(truth, (1, 9))
    if (post & ~pre).any():
        raise ValueError('Saved final FSDP is not a subset of replayed FSDP; use --full-replay before attributing conflicts')
    displaced = pre & ~post
    conflicts = []
    for label in np.unique(after[displaced]):
        if int(label) in (0, 1, 9):
            raise ValueError('Displaced FSDP must be won by a positive other-class logit')
        won = displaced & (after == label)
        conflicts.append(dict(case=case['case'], label=int(label), name=mapping[str(int(label))],
            displaced_voxels=int(won.sum()), true_fsdp_voxels_lost=int((won & gt).sum()),
            false_fsdp_voxels_removed=int((won & ~gt).sum())))
    row = dict(case=case['case'], before=metrics(gt, pre), after=metrics(gt, post),
        true_fsdp_voxels_lost=int((displaced & gt).sum()),
        false_fsdp_voxels_removed=int((displaced & ~gt).sum()),
        within_fsdp_overlap_voxels=int((binary_sides[1] & binary_sides[9]).sum()), conflicts=conflicts,
        sides={str(k): dict(name=mapping[str(k)], binary_before=metrics(truth == k, binary_sides[k]),
                           fsdp_exclusive_before=metrics(truth == k, before == k),
                           all17_after=metrics(truth == k, after == k)) for k in (1, 9)})
    row['delta_after_minus_before'] = row['after']['volume_dice'] - row['before']['volume_dice']
    return row


def verify_saved_scores(case, after, patient):
    actual = metrics(np.isin(case['native_target'], (1, 9)), np.isin(after, (1, 9)))
    for key in ('tp', 'fp', 'fn', 'target_voxels', 'predicted_voxels'):
        if actual[key] != patient['fsdp'][key]:
            raise ValueError('Saved prediction does not reproduce recorded FSDP confusion counts')
    for row in patient['classes']:
        current = metrics(case['native_target'] == row['label'], after == row['label'])
        if any(current[k] != row[k] for k in ('tp', 'fp', 'fn')):
            raise ValueError('Saved prediction does not reproduce recorded other-class confusion counts')


def infer_fsdp(model, case, entries, cache, device, full_replay, progress):
    from fsdp_research_model import run_sample
    shape = case['native_target'].shape
    before, fsdp_best = np.zeros(shape, np.uint8), np.zeros(shape, np.float32)
    final = np.zeros(shape, np.uint8) if full_replay else None
    final_best = np.zeros(shape, np.float32) if full_replay else None
    binary_sides = {}
    for entry in entries:
        label = entry['label']
        if not full_replay and label not in (1, 9):
            continue
        progress('class_inference', case=case['case'], label=label)
        sample = torch.load(checked_path(cache, entry), map_location='cpu', weights_only=False)
        if sample['case'] != case['case'] or sample['class_id'] != label:
            raise ValueError('Cached class/sample identity differs')
        seed = 2026 + int(case['case'].split('_')[-1]) * 100 + label
        with torch.inference_mode():
            _, outputs = run_sample(model, sample, device, seed)
        native = physical.restore_logits(outputs[5]['refined'][0, 0].float().cpu().numpy(), sample)
        logits = physical.xyz(physical.resample(physical.image_xyz(native, sample['native']),
                                               case['native'], physical.sitk.sitkLinear, -30.))
        if not np.isfinite(logits).all():
            raise ValueError('Nonfinite replay logits')
        if label in (1, 9):
            binary_sides[label] = logits > 0
            take = logits > fsdp_best
            before[take], fsdp_best[take] = label, logits[take]
        if full_replay:
            take = logits > final_best
            final[take], final_best[take] = label, logits[take]
        del sample, outputs, native, logits
    if set(binary_sides) != {1, 9}:
        raise ValueError('Both FSDP views are required')
    return before, binary_sides, final


def write_csv(path, rows):
    if not rows:
        return
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_completed_case(previous, arm, case, expected, source_export, checkpoint_sha256, full_replay=False):
    folder = previous / arm
    alias = case['case']
    record = folder / f'{alias}.json'
    names = ('fsdp_before', 'prediction17_after', 'fsdp_gt', 'true_fsdp_lost_to_other_classes')
    files = {name: folder / f'{alias}_{name}.nii.gz' for name in names}
    if not record.is_file() or not source_export.is_file() or not all(path.is_file() for path in files.values()):
        return None
    patient = experiment.read(record)
    if bool(patient.get('replay_full17', False)) != full_replay:
        return None
    if patient['case'] != alias or patient.get('source_prediction_sha256') != views.digest(source_export):
        raise ValueError('Resume source prediction provenance differs; retain old results and start a separate audit')
    if patient.get('checkpoint_sha256', checkpoint_sha256) != checkpoint_sha256:
        raise ValueError('Resume checkpoint identity differs')
    masks = {}
    reference = physical.image_xyz(case['native_target'], case['native'])
    for name, path in files.items():
        if patient.get('artifact_sha256') and views.digest(path) != patient['artifact_sha256'][name]:
            raise ValueError('Completed audit artifact checksum changed')
        image = physical.sitk.ReadImage(str(path))
        if not geometry_matches(image, reference):
            raise ValueError('Completed audit mask geometry differs')
        masks[name] = physical.xyz(image)
    original = physical.xyz(physical.sitk.ReadImage(str(source_export)))
    if not np.array_equal(masks['prediction17_after'], original):
        raise ValueError('Completed audit after-map differs from frozen source export')
    before, after = masks['fsdp_before'], masks['prediction17_after']
    if not np.isin(before, (0, 1, 9)).all():
        raise ValueError('Invalid resumed before-map labels')
    truth = case['native_target']
    gt = np.isin(truth, (1, 9))
    if not np.array_equal(masks['fsdp_gt'], np.where(gt, truth, 0)):
        raise ValueError('Completed audit GT differs from frozen native GT')
    pre, post = np.isin(before, (1, 9)), np.isin(after, (1, 9))
    if (post & ~pre).any():
        raise ValueError('Completed final FSDP is not a subset of before-map')
    lost = pre & gt & ~post
    if not np.array_equal(masks['true_fsdp_lost_to_other_classes'], lost):
        raise ValueError('Completed audit lost-voxel mask differs')
    for name, pred in (('before', pre), ('after', post)):
        actual = metrics(gt, pred)
        if actual != patient[name]:
            raise ValueError('Completed audit metrics differ from saved native masks')
    if any(patient['after'][key] != expected['fsdp'][key] for key in ('tp', 'fp', 'fn')):
        raise ValueError('Completed audit does not reproduce frozen checkpoint score')
    if (int(lost.sum()) != patient['true_fsdp_voxels_lost'] or
            int((pre & ~gt & ~post).sum()) != patient['false_fsdp_voxels_removed']):
        raise ValueError('Completed audit displacement counts differ')
    if sorted(c['label'] for c in patient['conflicts']) != np.unique(after[pre & ~post]).tolist():
        raise ValueError('Completed audit conflict class coverage differs')
    for conflict in patient['conflicts']:
        won = pre & ~post & (after == conflict['label'])
        if (int(won.sum()) != conflict['displaced_voxels'] or
                int((won & gt).sum()) != conflict['true_fsdp_voxels_lost'] or
                int((won & ~gt).sum()) != conflict['false_fsdp_voxels_removed']):
            raise ValueError('Completed audit conflict attribution differs')
    for label in (1, 9):
        side = patient['sides'][str(label)]
        if (side['fsdp_exclusive_before'] != metrics(truth == label, before == label)
                or side['all17_after'] != metrics(truth == label, after == label)):
            raise ValueError('Completed per-side exclusive metrics differ')
    patient.update(checkpoint_sha256=checkpoint_sha256, resumed_from=str(record.resolve()),
                   resumed_record_sha256=views.digest(record),
                   resumed_legacy_side_metrics=patient.get('resumed_legacy_side_metrics',
                                                           not bool(patient.get('artifact_sha256'))))
    return patient, files


def load_model(bundle, root, summary, config, device):
    from train_sam_refine32 import build
    from fsdp_research_model import ResearchModel
    np.random.seed(2026)
    torch.manual_seed(2026)
    params = bundle['source_parameters']
    original, _ = build(SimpleNamespace(sam_dir=Path(params['sam_dir']), checkpoint=Path(params['checkpoint'])))
    model = ResearchModel.from_foundation(original, 'history')
    del original
    saved = torch.load(root / 'model_best.pth', map_location='cpu', weights_only=False)
    if saved['config'] != config or saved['epoch'] != summary['best_epoch']:
        raise ValueError('Selected checkpoint config/epoch differs')
    model.load_state_dict(saved['model_state_dict'], strict=True)
    del saved
    model = model.to(device).eval()
    model.requires_grad_(False)
    model.amp_dtype = torch.bfloat16
    return model


def audit(args):
    from evaluate_sam_parts_test import frozen_inputs
    bundle = experiment.read(args.cache_dir / 'prepared.json')
    experiment.check_cohort(bundle['rows'])
    if not bundle['complete'] or bundle['test_images_read'] or bundle['labels'] != list(range(1, 18)):
        raise ValueError('Verified train/val17-class cache is required')
    if views.digest(Path(experiment.__file__)) != bundle['identity']['code_sha256']:
        raise ValueError('Frozen experiment implementation changed')
    if views.digest(Path(experiment.grid_fitting.__file__)) != bundle['identity']['grid_code_sha256']:
        raise ValueError('Frozen grid implementation changed')
    _, warm_summary, proof, _, _ = frozen_inputs(SimpleNamespace(
        run_dir=Path(bundle['source_run']), audit=args.source_audit, manifest=args.manifest))
    if (warm_summary['checkpoint_sha256'] != bundle['identity']['source_checkpoint_sha256']
            or views.digest(args.source_audit) != bundle['identity']['source_audit_sha256']
            or proof['normalization'] != bundle['normalization']):
        raise ValueError('Warm-start provenance differs')
    if args.output.exists():
        raise FileExistsError('Use a new audit output directory')
    for protected in (args.run_dir.resolve(), args.cache_dir.resolve(), Path(bundle['source_run']).resolve()):
        if args.output.resolve() == protected or args.output.resolve().is_relative_to(protected):
            raise ValueError('Audit outputs must be separate from source runs/caches')
    sources = {}
    for arm in ('fsdp_only', 'joint17'):
        root = args.run_dir / arm
        summary, config = experiment.read(root / 'summary.json'), experiment.read(root / 'config.json')
        if (not summary['complete'] or summary['test_images_read'] or config['test_images_read']
                or config['arm'] != arm or config['source'] != bundle['identity']
                or config['cache_sha256'] != views.digest(args.cache_dir / 'prepared.json')
                or views.digest(root / 'model_best.pth') != summary['checkpoint_sha256']):
            raise ValueError('Completed arm/checkpoint/cache provenance differs')
        sources[arm] = (root, summary, config)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(args.output.parent).free < 4 * 2**30:
        raise ValueError('Need at least4GiBfree for audit masks; no source files are removed')
    args.output.mkdir()
    def progress(stage, **detail):
        value = dict(complete=False, stage=stage, test_images_read=False, optimizer_updates=0, **detail)
        atomic_json(args.output / 'progress.json', value)
        print(json.dumps(value), flush=True)
    progress('checking_device')
    device = torch.device(args.device)
    if device.type != 'cuda' or not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise ValueError('Use the original CUDA/BF16 environment')
    from train_fsdp_research import allocator_limit
    allocator_limit(device)
    results = {}
    for arm, (root, summary, config) in sources.items():
        model = None
        out = args.output / arm
        out.mkdir()
        patients = []
        expected = {p['case']: p for p in summary['best_metrics']['patients']}
        for row in (r for r in bundle['rows'] if r['split'] == 'val'):
            progress('loading_case', arm=arm, case=row['case'])
            if views.digest(row['path']) != row['sha256']:
                raise ValueError('Native validation cache changed')
            case = torch.load(row['path'], map_location='cpu', weights_only=False)
            if args.resume_from is not None:
                source_export = root / 'best_exports' / f'{row["case"]}_prediction17.nii.gz'
                completed = load_completed_case(args.resume_from, arm, case, expected[row['case']],
                                                source_export, summary['checkpoint_sha256'], args.full_replay)
                if completed is not None:
                    patient, files = completed
                    if shutil.disk_usage(out).free < 2 * 2**30:
                        raise ValueError('Insufficient free space to copy completed audit masks')
                    for name, path in files.items():
                        shutil.copy2(path, out / path.name)
                    patient['artifact_sha256'] = {name: views.digest(out / path.name) for name, path in files.items()}
                    atomic_json(out / f'{row["case"]}.json', patient)
                    patients.append(patient)
                    print(f'{arm}/{row["case"]}: verified saved result reused; no inference', flush=True)
                    del case
                    continue
            entries = [e for e in bundle['entries']['val'] if e['case'] == row['case']]
            if [e['label'] for e in entries] != sorted(k for k in range(1, 18) if row['counts'][str(k)]):
                raise ValueError('Frozen validation view order/coverage differs')
            if model is None:
                progress('loading_model_cpu', arm=arm)
                model = load_model(bundle, root, summary, config, device)
            before, sides, final = infer_fsdp(model, case, entries, args.cache_dir, device,
                args.full_replay, lambda stage, **kw: progress(stage, arm=arm, **kw))
            source_prediction = None
            if final is None:
                source_prediction = root / 'best_exports' / f'{row["case"]}_prediction17.nii.gz'
                image = physical.sitk.ReadImage(str(source_prediction))
                if not geometry_matches(image, physical.image_xyz(case['native_target'], case['native'])):
                    raise ValueError('Saved prediction geometry differs')
                final = physical.xyz(image)
            verify_saved_scores(case, final, expected[row['case']])
            patient = compare(case, before, sides, final, bundle['mapping'])
            if source_prediction is not None:
                patient['source_prediction_sha256'] = views.digest(source_prediction)
            elif (root / 'best_exports' / f'{row["case"]}_prediction17.nii.gz').is_file():
                patient['source_prediction_sha256'] = views.digest(root / 'best_exports' / f'{row["case"]}_prediction17.nii.gz')
            patients.append(patient)
            if shutil.disk_usage(out).free < 2 * 2**30:
                raise ValueError('Stopping audit before free disk falls below2GiB')
            lost = np.isin(before, (1, 9)) & np.isin(case['native_target'], (1, 9)) & ~np.isin(final, (1, 9))
            for name, mask in (('fsdp_before', before), ('prediction17_after', final),
                               ('fsdp_gt', np.where(np.isin(case['native_target'], (1, 9)), case['native_target'], 0)),
                               ('true_fsdp_lost_to_other_classes', lost.astype(np.uint8))):
                physical.sitk.WriteImage(physical.image_xyz(mask, case['native']), str(out / f'{row["case"]}_{name}.nii.gz'), True)
            patient['checkpoint_sha256'] = summary['checkpoint_sha256']
            patient['replay_full17'] = args.full_replay
            patient['artifact_sha256'] = {name: views.digest(out / f'{row["case"]}_{name}.nii.gz') for name in
                ('fsdp_before', 'prediction17_after', 'fsdp_gt', 'true_fsdp_lost_to_other_classes')}
            atomic_json(out / f'{row["case"]}.json', patient)
            print(f'{arm}/{row["case"]}: before={patient["before"]["volume_dice"]:.2%}; '
                  f'after={patient["after"]["volume_dice"]:.2%}; TP lost={patient["true_fsdp_voxels_lost"]}', flush=True)
            del case, before, sides, final, lost
        if len(patients) != 10:
            raise ValueError('All10validation patients are required')
        after_dice = float(np.mean([p['after']['volume_dice'] for p in patients]))
        if abs(after_dice - summary['best_metrics']['fsdp_volume_dice']) > 1e-4:
            raise ValueError('Final map does not reproduce selected-checkpoint FSDP Dice')
        result = dict(before_volume_dice=float(np.mean([p['before']['volume_dice'] for p in patients])),
            after_volume_dice=after_dice, true_fsdp_voxels_lost=sum(p['true_fsdp_voxels_lost'] for p in patients),
            false_fsdp_voxels_removed=sum(p['false_fsdp_voxels_removed'] for p in patients),
            checkpoint_sha256=summary['checkpoint_sha256'], best_epoch=summary['best_epoch'], patients=patients)
        result['delta_after_minus_before'] = result['after_volume_dice'] - result['before_volume_dice']
        results[arm] = result
        write_csv(out / 'patients.csv', [dict(case=p['case'], before_dice=p['before']['volume_dice'],
            after_dice=p['after']['volume_dice'], true_fsdp_voxels_lost=p['true_fsdp_voxels_lost'],
            false_fsdp_voxels_removed=p['false_fsdp_voxels_removed']) for p in patients])
        write_csv(out / 'conflicts.csv', [c for p in patients for c in p['conflicts']])
        atomic_json(out / 'summary.json', result)
        del model
        torch.cuda.empty_cache()
    report = dict(complete=True, split='validation', patients_per_arm=10, optimizer_updates=0,
        test_images_read=False, results=results, device=args.device, precision='CUDA BF16 autocast',
        allocator_budget_gib=os.environ.get('FSDP_RESEARCH_GPU_MEMORY_GIB'),
        full_replay=args.full_replay, cache_sha256=views.digest(args.cache_dir / 'prepared.json'),
        source_run=str(args.run_dir.resolve()), code_sha256=views.digest(Path(__file__)),
        resumed_from=str(args.resume_from) if args.resume_from is not None else None,
        interpretation='Frozen GTROI/5points validation; premerge FSDP union versus final exclusive17map; '
                       'positive-logit winners can remove true positives and false positives; no tuning')
    atomic_json(args.output / 'summary.json', report)
    atomic_json(args.output / 'progress.json', dict(complete=True, test_images_read=False, optimizer_updates=0))
    print(json.dumps(dict(complete=True, results={arm: {k: v for k, v in r.items() if k != 'patients'}
                                                  for arm, r in results.items()}), indent=2), flush=True)


def main():
    project = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, default=project / 'runs/sam_all_parts_20261207T125308Z_826462')
    parser.add_argument('--cache-dir', type=Path, default=project / 'outputs/private/sam_all_parts_cache_v1')
    parser.add_argument('--source-audit', type=Path, default=project / 'logs/sam_other_parts/sam_other_parts_20261127T084702Z_384068.audit.json')
    parser.add_argument('--manifest', type=Path, default=project / 'data/processed/private/fsdp/manifest.json')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--full-replay', action='store_true')
    parser.add_argument('--resume-from', type=Path,
                        help='Verify and copy completed patients from a prior interrupted audit into a new output')
    args = parser.parse_args()
    for name in ('run_dir', 'cache_dir', 'source_audit', 'manifest', 'output'):
        setattr(args, name, getattr(args, name).expanduser().resolve())
    if args.resume_from is not None:
        args.resume_from = args.resume_from.expanduser().resolve()
        if not args.resume_from.is_dir() or args.resume_from == args.output:
            parser.error('--resume-from must be a separate existing audit directory')
    torch.set_num_threads(2)
    physical.sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(2)
    existed = args.output.exists()
    try:
        audit(args)
    except Exception as error:
        if not existed and args.output.exists():
            atomic_json(args.output / 'failure.json', dict(complete=False, error=str(error), test_images_read=False))
        raise


if __name__ == '__main__':
    main()
