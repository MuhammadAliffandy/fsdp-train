#!/usr/bin/env python3
"""Frozen-checkpoint FSDP train/validation quality audit and native CT overlays."""
import argparse
import fcntl
import json
from pathlib import Path
import shutil
from types import SimpleNamespace

import numpy as np
import torch

import physical_fsdp as physical
import sam_other_parts_data as views
import train_sam_all_parts as experiment
import audit_sam_fsdp_merge as merge
from audit_test_ground_truth import geometry_matches
from sam_parts_test_cache import atomic_json

ARMS = ('fsdp_only', 'joint17')


def measure(case, prediction):
    truth = case['native_target']
    if prediction.shape != truth.shape or not np.isin(prediction, (0, 1, 9)).all():
        raise ValueError('Expected native exclusive FSDP prediction')
    result = dict(case=case['case'], **merge.metrics(np.isin(truth, (1, 9)), np.isin(prediction, (1, 9))))
    voxel_mm3 = float(np.prod(case['native']['spacing']))
    result.update(predicted_to_gt_volume_ratio=result['predicted_voxels'] / result['target_voxels'],
                  gt_volume_mm3=result['target_voxels'] * voxel_mm3,
                  predicted_volume_mm3=result['predicted_voxels'] * voxel_mm3,
                  sides={str(k): merge.metrics(truth == k, prediction == k) for k in (1, 9)})
    return result


def aggregate(patients):
    if not patients:
        raise ValueError('Cannot aggregate an empty cohort')
    totals = {key: sum(p[key] for p in patients) for key in ('tp', 'fp', 'fn')}
    denominator = 2 * totals['tp'] + totals['fp'] + totals['fn']
    return dict(patients=len(patients), volume_dice=float(np.mean([p['volume_dice'] for p in patients])),
        mean_precision=float(np.mean([p['precision'] for p in patients])),
        mean_recall=float(np.mean([p['recall'] for p in patients])),
        median_predicted_to_gt_volume_ratio=float(np.median([p['predicted_to_gt_volume_ratio'] for p in patients])),
        empty_predictions=sum(p['predicted_voxels'] == 0 for p in patients),
        micro_volume_dice=2 * totals['tp'] / denominator, totals=totals,
        RFSDP_volume_dice=float(np.mean([p['sides']['1']['volume_dice'] for p in patients])),
        LFSDP_volume_dice=float(np.mean([p['sides']['9']['volume_dice'] for p in patients])),
        worst_cases=[p['case'] for p in sorted(patients, key=lambda p: (p['volume_dice'], p['case']))[:3]])


def render(path, case, prediction, patient, arm, split):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    raw, native = case['raw_native'], case['native']
    truth = np.where(np.isin(case['native_target'], (1, 9)), case['native_target'], 0)
    fig, axes = plt.subplots(3, 4, figsize=(16, 11))
    for row, axis in enumerate((2, 1, 0)):
        index = int(np.argmax((truth > 0).sum(axis=tuple(i for i in range(3) if i != axis))))
        ct, gt, pred = [np.take(a, index, axis=axis).T for a in (raw, truth, prediction)]
        plane_axes = [i for i in range(3) if i != axis]
        aspect = native['spacing'][plane_axes[1]] / native['spacing'][plane_axes[0]]
        points = np.argwhere((gt > 0) | (pred > 0))
        margin = np.ceil(5 / np.asarray(native['spacing'])[plane_axes][::-1]).astype(int)
        low, high = np.maximum(0, points.min(0) - margin), np.minimum(gt.shape, points.max(0) + margin + 1)
        overlays = []
        for mask in (gt, pred):
            rgba = np.zeros((*mask.shape, 4))
            rgba[mask == 1], rgba[mask == 9] = [.15, .7, .35, .55], [1., .55, .1, .55]
            overlays.append(rgba)
        error = np.zeros((*gt.shape, 4))
        error[(gt > 0) & (gt == pred)] = [.15, .7, .35, .7]
        error[(gt == 0) & (pred > 0)] = [.85, .2, .6, .7]
        error[(gt > 0) & (pred == 0)] = [.1, .7, .9, .7]
        error[(gt > 0) & (pred > 0) & (gt != pred)] = [1., .75, .1, .7]
        for col, ax in enumerate(axes[row]):
            ax.imshow(ct, cmap='gray', vmin=-1200, vmax=1200, origin='lower', aspect=aspect)
            if col:
                ax.imshow((*overlays, error)[col - 1], origin='lower', aspect=aspect, interpolation='nearest')
            ax.set_xlim(low[1] - .5, high[1] - .5)
            ax.set_ylim(low[0] - .5, high[0] - .5)
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 0:
                ax.set_title(('Native CT', 'CT + GT', 'CT + FSDP prediction', 'CT + errors')[col])
            if col == 0:
                ax.set_ylabel(f'Native {"XYZ"[axis]} index {index}')
    fig.suptitle(f'{arm} / {split} / {case["case"]} / premerge FSDP\n'
                 f'Dice {patient["volume_dice"]:.2%}   Precision {patient["precision"]:.2%}   '
                 f'Recall {patient["recall"]:.2%}   Pred/GT volume {patient["predicted_to_gt_volume_ratio"]:.2f}', fontsize=16)
    fig.legend(handles=[Patch(color=c, label=n) for c, n in (
        ('#26b359', 'RFSDP / correct class'), ('#ff8c1a', 'LFSDP'),
        ('#d93399', 'False positive'), ('#1ab3e6', 'False negative'), ('#ffbf1a', 'Wrong side'))],
        loc='lower center', bbox_to_anchor=(.5, .045), ncol=5, frameon=False)
    fig.text(.5, .012, 'Frozen assisted FSDP: GT ROI + 5 oracle points per side; no augmentation or tuning.\n'
             'Native index planes with maximum GT area; 5 mm display margin; CT intensity window [-1200,1200]. '
             'Worst 3 patients per split are shown; CSV covers every patient. No test images.', ha='center', fontsize=8)
    fig.subplots_adjust(top=.88, bottom=.12, hspace=.09, wspace=.04)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def cached_result(root, row, checkpoint):
    record = root / f'{row["case"]}.json'
    if not record.exists():
        return None
    result = experiment.read(record)
    mask = root / f'{row["case"]}_fsdp.nii.gz'
    if (result['case'] != row['case'] or result['native_sha256'] != row['sha256']
            or result['checkpoint_sha256'] != checkpoint or not mask.is_file()
            or views.digest(mask) != result['prediction_sha256']):
        raise ValueError('Completed quality audit record or prediction changed')
    if views.digest(row['path']) != row['sha256']:
        raise ValueError('Frozen native train/validation cache changed')
    case = torch.load(row['path'], map_location='cpu', weights_only=False)
    image = physical.sitk.ReadImage(str(mask))
    if not geometry_matches(image, physical.image_xyz(case['native_target'], case['native'])):
        raise ValueError('Saved quality mask geometry changed')
    actual = measure(case, physical.xyz(image))
    if any(result.get(key) != value for key, value in actual.items()):
        raise ValueError('Saved quality metrics do not reproduce the native mask')
    return result


def run(args):
    from evaluate_sam_parts_test import frozen_inputs
    bundle = experiment.read(args.cache_dir / 'prepared.json')
    experiment.check_cohort(bundle['rows'])
    merged = experiment.read(args.merge_dir / 'summary.json')
    if (not bundle['complete'] or bundle['test_images_read'] or not merged['complete']
            or merged['test_images_read'] or merged['patients_per_arm'] != 10
            or bundle['labels'] != list(range(1, 18))
            or merged['cache_sha256'] != views.digest(args.cache_dir / 'prepared.json')
            or Path(merged['source_run']).resolve() != args.run_dir):
        raise ValueError('Completed frozen train/val cache and merge audit are required')
    if (views.digest(Path(experiment.__file__)) != bundle['identity']['code_sha256']
            or views.digest(Path(experiment.grid_fitting.__file__)) != bundle['identity']['grid_code_sha256']):
        raise ValueError('Frozen experiment implementation changed')
    _, warm, proof, _, _ = frozen_inputs(SimpleNamespace(run_dir=Path(bundle['source_run']),
        audit=args.source_audit, manifest=args.manifest))
    if (warm['checkpoint_sha256'] != bundle['identity']['source_checkpoint_sha256']
            or views.digest(args.source_audit) != bundle['identity']['source_audit_sha256']
            or proof['normalization'] != bundle['normalization']):
        raise ValueError('Frozen model/data provenance differs')
    sources = {}
    for arm in ARMS:
        root = args.run_dir / arm
        summary, config = experiment.read(root / 'summary.json'), experiment.read(root / 'config.json')
        if (not summary['complete'] or summary['test_images_read'] or config['test_images_read']
                or config['source'] != bundle['identity'] or config['arm'] != arm
                or config['cache_sha256'] != views.digest(args.cache_dir / 'prepared.json')
                or views.digest(root / 'model_best.pth') != summary['checkpoint_sha256']
                or merged['results'][arm]['checkpoint_sha256'] != summary['checkpoint_sha256']):
            raise ValueError('Frozen arm/checkpoint identity differs')
        sources[arm] = (root, summary, config)
    for protected in (args.cache_dir, args.run_dir, args.merge_dir, Path(bundle['source_run']).resolve()):
        if args.output == protected or args.output.is_relative_to(protected):
            raise ValueError('Quality audit outputs must be separate from source directories')
    identity = dict(checkpoints={arm: value[1]['checkpoint_sha256'] for arm, value in sources.items()},
        cache_sha256=views.digest(args.cache_dir / 'prepared.json'),
        merge_summary_sha256=views.digest(args.merge_dir / 'summary.json'),
        code_sha256=views.digest(Path(__file__)), merge_code_sha256=views.digest(Path(merge.__file__)),
        protocol='Premerge exclusive RFSDP/LFSDP union; native full GT; five oracle points/side; seed2026+caseIndex*100+label')
    existed = args.output.exists()
    if existed and (not args.resume or not (args.output / 'contract.json').is_file()
                    or experiment.read(args.output / 'contract.json') != identity):
        raise ValueError('Use --resume with the same quality-audit contract or choose a new output')
    args.output.mkdir(parents=True, exist_ok=True)
    atomic_json(args.output / 'contract.json', identity)
    args.contract_verified = True
    if shutil.disk_usage(args.output).free < 4 * 2**30:
        raise ValueError('Need at least 4 GiB free; no source files are removed')
    def progress(stage, **detail):
        item = dict(complete=False, stage=stage, optimizer_updates=0, test_images_read=False, **detail)
        atomic_json(args.output / 'progress.json', item)
        print(json.dumps(item), flush=True)
    for arm, (root, summary, config) in sources.items():
        model = None
        folder = args.output / arm
        folder.mkdir(exist_ok=True)
        for row in bundle['rows']:
            if row['split'] != ('val' if args.phase == 'validation' else 'train'):
                continue
            progress('checking_case', arm=arm, split=row['split'], case=row['case'])
            if views.digest(row['path']) != row['sha256']:
                raise ValueError('Frozen native train/validation cache changed')
            previous = cached_result(folder, row, summary['checkpoint_sha256'])
            if previous is not None:
                print(f'{arm}/{row["case"]}: verified saved quality result reused', flush=True)
                continue
            case = torch.load(row['path'], map_location='cpu', weights_only=False)
            if case['case'] != row['case']:
                raise ValueError('Native case alias differs from the frozen cohort')
            source_mask = None
            if row['split'] == 'val':
                source_mask = args.merge_dir / arm / f'{row["case"]}_fsdp_before.nii.gz'
                source_record = experiment.read(args.merge_dir / arm / f'{row["case"]}.json')
                if source_record.get('artifact_sha256') and views.digest(source_mask) != source_record['artifact_sha256']['fsdp_before']:
                    raise ValueError('Completed merge-audit validation mask changed')
                image = physical.sitk.ReadImage(str(source_mask))
                if not geometry_matches(image, physical.image_xyz(case['native_target'], case['native'])):
                    raise ValueError('Validation mask geometry differs')
                prediction = physical.xyz(image)
                result = measure(case, prediction)
                expected = next(p for p in merged['results'][arm]['patients'] if p['case'] == row['case'])['before']
                if any(result[k] != expected[k] for k in ('tp', 'fp', 'fn', 'volume_dice')):
                    raise ValueError('Validation premerge metrics failed reproduction')
            else:
                if model is None:
                    device = torch.device(args.device)
                    if device.type != 'cuda' or not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
                        raise ValueError('Training-set inference requires the original CUDA/BF16 environment')
                    from train_fsdp_research import allocator_limit
                    allocator_limit(device)
                    progress('loading_frozen_model', arm=arm)
                    model = merge.load_model(bundle, root, summary, config, device)
                entries = [e for e in bundle['entries']['train'] if e['case'] == row['case']]
                prediction, sides, _ = merge.infer_fsdp(model, case, entries, args.cache_dir, device, False,
                    lambda stage, **kw: progress(stage, arm=arm, split='train', **kw))
                del sides
                result = measure(case, prediction)
            if shutil.disk_usage(args.output).free < 2 * 2**30:
                raise ValueError('Stopping before free disk falls below 2 GiB')
            path = folder / f'{row["case"]}_fsdp.nii.gz'
            temporary = folder / f'{row["case"]}_fsdp.tmp.nii.gz'
            physical.sitk.WriteImage(physical.image_xyz(prediction, case['native']), str(temporary), True)
            temporary.replace(path)
            result.update(split=row['split'], checkpoint_sha256=summary['checkpoint_sha256'],
                          native_sha256=row['sha256'], prediction_sha256=views.digest(path))
            if source_mask is not None:
                result['merge_source_mask_sha256'] = views.digest(source_mask)
            atomic_json(folder / f'{row["case"]}.json', result)
            print(f'{arm}/{row["case"]}: Dice={result["volume_dice"]:.2%}; '
                  f'precision={result["precision"]:.2%}; recall={result["recall"]:.2%}; '
                  f'pred/GT={result["predicted_to_gt_volume_ratio"]:.2f}', flush=True)
            del case, prediction
        if model is not None:
            del model
            torch.cuda.empty_cache()
    report = dict(complete=True, scope='premerge FSDP; frozen assisted inference',
                  optimizer_updates=0, test_images_read=False, source_run=str(args.run_dir),
                  merge_audit=str(args.merge_dir), checkpoints=identity['checkpoints'], results={})
    for arm, (_, summary, _) in sources.items():
        result = {}
        for split, expected_count in (('train', 53), ('val', 10)):
            patients = []
            for row in (r for r in bundle['rows'] if r['split'] == split):
                patient = cached_result(args.output / arm, row, summary['checkpoint_sha256'])
                if patient is not None:
                    patients.append(patient)
            if len(patients) != expected_count:
                report['complete'] = False
            if not patients:
                continue
            result[split] = aggregate(patients)
            result[split].update(complete=len(patients) == expected_count, expected_patients=expected_count)
            rows = [{key: value for key, value in p.items() if key != 'sides'} for p in patients]
            merge.write_csv(args.output / arm / f'{split}_patients.csv', rows)
            merge.write_csv(args.output / arm / f'{split}_sides.csv', [
                dict(case=p['case'], side='RFSDP' if label == '1' else 'LFSDP', **metrics)
                for p in patients for label, metrics in p['sides'].items()])
            for alias in result[split]['worst_cases']:
                row = next(r for r in bundle['rows'] if r['case'] == alias)
                case = torch.load(row['path'], map_location='cpu', weights_only=False)
                prediction = physical.xyz(physical.sitk.ReadImage(str(args.output / arm / f'{alias}_fsdp.nii.gz')))
                patient = next(p for p in patients if p['case'] == alias)
                render(args.output / arm / 'figures' / f'{alias}.png', case, prediction, patient, arm, split)
                del case, prediction
        if all(result.get(split, {}).get('complete') for split in ('train', 'val')):
            result['train_minus_val_volume_dice'] = result['train']['volume_dice'] - result['val']['volume_dice']
        report['results'][arm] = result
    atomic_json(args.output / ('summary.json' if report['complete'] else 'partial_summary.json'), report)
    atomic_json(args.output / 'progress.json', dict(complete=report['complete'], stage='phase_complete',
        phase=args.phase, optimizer_updates=0, test_images_read=False))
    print(json.dumps(report, indent=2), flush=True)


def main():
    project = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=('validation', 'train'), required=True)
    parser.add_argument('--run-dir', type=Path, default=project / 'runs/sam_all_parts_20261207T125308Z_826462')
    parser.add_argument('--cache-dir', type=Path, default=project / 'outputs/private/sam_all_parts_cache_v1')
    parser.add_argument('--merge-dir', type=Path, required=True)
    parser.add_argument('--source-audit', type=Path, default=project / 'logs/sam_other_parts/sam_other_parts_20261127T084702Z_384068.audit.json')
    parser.add_argument('--manifest', type=Path, default=project / 'data/processed/private/fsdp/manifest.json')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    for key in ('run_dir', 'cache_dir', 'merge_dir', 'source_audit', 'manifest', 'output'):
        setattr(args, key, getattr(args, key).expanduser().resolve())
    torch.set_num_threads(2)
    physical.sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(2)
    lock_dir = project / 'logs/sam_fsdp_quality'
    lock_dir.mkdir(parents=True, exist_ok=True)
    with (lock_dir / 'audit.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            run(args)
        except Exception as error:
            if getattr(args, 'contract_verified', False):
                atomic_json(args.output / 'failure.json', dict(complete=False, error=str(error), test_images_read=False))
            raise


if __name__ == '__main__':
    main()
