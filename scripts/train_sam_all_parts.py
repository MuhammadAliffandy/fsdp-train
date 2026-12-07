#!/usr/bin/env python3
"""Compare FSDP-only and FSDP-focused 17-structure continuation from the same frozen SAM weights."""
import argparse
from collections import Counter
import fcntl
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import physical_fsdp as physical
import sam_other_parts_data as views
from sam_parts_test_cache import atomic_json, save_tensor, checked_path
import sam_all_parts_grid as grid_fitting

LABELS = tuple(range(1, 18))
FSDP = (1, 9)


def read(path):
    return json.loads(Path(path).read_text())


def check_cohort(rows):
    expected = {('train', f'train_{i:02d}') for i in range(1, 55) if i != 28}
    expected |= {('val', f'val_{i:02d}') for i in range(1, 11)}
    if len(rows) != 63 or {(r['split'], r['case']) for r in rows} != expected:
        raise ValueError('Only the frozen53train/10val cohort is allowed; no test or train_28')


def prepare(args):
    from evaluate_sam_parts_test import frozen_inputs
    config, summary, proof, source, _ = frozen_inputs(SimpleNamespace(
        run_dir=args.source_run, audit=args.source_audit, manifest=args.manifest))
    check_cohort(proof['rows'])
    if views.digest(proof['prepared_path']) != proof['prepared_sha256']:
        raise ValueError('Original multiclass cache catalog changed')
    catalog = read(proof['prepared_path'])
    identity = dict(source_checkpoint_sha256=summary['checkpoint_sha256'],
                    source_config_sha256=views.digest(args.source_run / 'config.json'),
                    source_audit_sha256=views.digest(args.source_audit), manifest_sha256=proof['manifest_sha256'],
                    code_sha256=views.digest(Path(__file__)), normalization=proof['normalization'],
                    grid_code_sha256=views.digest(Path(grid_fitting.__file__)))
    root = args.cache_dir.resolve()
    for protected in (args.source_run.resolve(), Path(proof['prepared_path']).resolve().parent.parent):
        if root == protected or root.is_relative_to(protected):
            raise ValueError('New cache must be outside frozen source runs')
    root.mkdir(parents=True, exist_ok=True)
    with (root / 'prepare.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = root / 'prepared.json'
        if path.exists():
            bundle = read(path)
            if bundle['identity'] != identity or not bundle['complete'] or bundle['test_images_read']:
                raise ValueError('Cache contract changed; choose a separate SAM_ALL_CACHE_DIR')
            for row in bundle['rows']:
                if views.digest(row['path']) != row['sha256']:
                    raise ValueError('Native source cache changed')
            for split in ('train', 'val'):
                for entry in bundle['entries'][split]:
                    checked_path(root, entry)
            print(f'17-structure CPU cache verified: {root}', flush=True)
            return
        extents = {label: [] for label in FSDP}
        rows = []
        for old in proof['rows']:
            if views.digest(old['path']) != old['sha256']:
                raise ValueError('Native source cache changed')
            case = torch.load(old['path'], map_location='cpu', weights_only=False)
            coverage = [r for r in catalog['coverage'][old['split']] if r['case'] == old['case']]
            if {int(r['label']) for r in coverage} != set(LABELS):
                raise ValueError('Original coverage must contain all17class IDs')
            views.validate_case(case, old['split'], old['case'], coverage)
            counts = {str(k): int((case['native_target'] == k).sum()) for k in LABELS}
            if not all(counts[str(k)] for k in FSDP):
                raise ValueError(f'{old["case"]}: both original FSDP annotations are required')
            if old['split'] == 'train':
                for label in FSDP:
                    low, high = physical.world_bounds(case['native_target'] == label, case['native'])
                    extents[label].append(high - low)
            rows.append({**old, 'counts': counts})
            del case
        shape = np.array([96, 160, 208])
        plans = {**proof['plans'], **{str(k): dict(shape=shape.tolist(),
                 spacing=np.maximum(.25, (np.max(extents[k], axis=0) + 12) / (shape - 1)).tolist()) for k in FSDP}}
        fitted_path = root / 'fsdp_grid_plans.json'
        if fitted_path.exists() and read(fitted_path)['identity'] == identity:
            fitted = read(fitted_path)['plans']
        else:
            fitted = grid_fitting.fit(rows, plans, root / 'grid_planning.json')
            atomic_json(fitted_path, dict(identity=identity, plans=fitted))
        plans.update(fitted)
        entries = dict(train=[], val=[])
        for row in rows:
            case = torch.load(row['path'], map_location='cpu', weights_only=False)
            for label in LABELS:
                if not row['counts'][str(label)]:
                    continue
                sample = views.make_view(case, label, plans[str(label)], proof['normalization'])
                if int(sample['native_target'].sum()) != row['counts'][str(label)]:
                    raise ValueError('Native class scoring target lost voxels')
                if row['split'] == 'train' and (sample['metadata']['target_retention'] < 1 - 1e-6
                                               or sample['roundtrip_dice'] < .95):
                    raise ValueError(f'{sample["name"]}: training grid integrity gate failed; '
                                     f'retention={sample["metadata"]["target_retention"]}; '
                                     f'roundtrip={sample["roundtrip_dice"]}; inspect train-only geometry')
                sample.pop('raw_native', None)
                record = save_tensor(root, f'samples/{sample["name"]}.pt', sample)
                entries[row['split']].append(dict(case=row['case'], label=label,
                    target_retention=sample['metadata']['target_retention'], **record))
                print(f'CPU prepared {sample["name"]}', flush=True)
                del sample
            del case
        atomic_json(path, dict(complete=True, test_images_read=False, identity=identity, rows=rows,
            entries=entries, plans=plans, normalization=proof['normalization'], mapping=config['mapping'],
            source_parameters=source['parameters'], source_config=config, source_best_epoch=summary['best_epoch'],
            source_run=str(args.source_run.resolve()), labels=list(LABELS),
            protocol='53train/10val; GT-present class ROI +5oracle points; full native GT; no test reads'))
        print(f'17-structure CPU cache complete: {root}', flush=True)


def epoch_samples(entries, arm, seed):
    groups = {label: [i for i, row in enumerate(entries) if row['label'] == label] for label in FSDP}
    others = [i for i, row in enumerate(entries) if row['label'] not in FSDP]
    if not all(groups.values()) or not others or arm not in ('fsdp_only', 'joint17'):
        raise ValueError('Both FSDP sides and other structures must have training views')
    rng = np.random.default_rng(seed)
    # Each joint epoch visits every other-structure view and equally many FSDP views.
    count = len(others)
    def balanced_sides(number, offset=0):
        pools = {label: [] for label in FSDP}
        result = []
        for i in range(number):
            label = FSDP[(i + offset) % 2]
            if not pools[label]:
                pools[label] = rng.permutation(groups[label]).tolist()
            result.append(pools[label].pop())
        return result
    fsdp = balanced_sides(count, seed % 2)
    rest = others if arm == 'joint17' else balanced_sides(count, (seed + count) % 2)
    return rng.permutation(fsdp + rest).tolist()


def binary_metrics(gt, pred, spacing, surface_function):
    g, p, tp = int(gt.sum()), int(pred.sum()), int((gt & pred).sum())
    if not g:
        raise ValueError('Cannot score absent reference anatomy')
    return dict(volume_dice=2 * tp / (g + p), precision=tp / p if p else 0., recall=tp / g,
                target_voxels=g, predicted_voxels=p, tp=tp, fp=p-tp, fn=g-tp,
                **surface_function(np.flatnonzero(pred), np.flatnonzero(gt), gt.shape, spacing))


def score_case(case, prediction, mapping, surface_function):
    truth, spacing = case['native_target'], case['native']['spacing']
    rows = [dict(case=case['case'], label=k, name=mapping[str(k)],
                 **binary_metrics(truth == k, prediction == k, spacing, surface_function))
            for k in LABELS if (truth == k).any()]
    fsdp = binary_metrics(np.isin(truth, FSDP), np.isin(prediction, FSDP), spacing, surface_function)
    return dict(case=case['case'], fsdp=fsdp, classes=rows,
                other_volume_dice=float(np.mean([r['volume_dice'] for r in rows if r['label'] not in FSDP])),
                all17_volume_dice=float(np.mean([r['volume_dice'] for r in rows])))


def validate(model, bundle, root, device, export=None):
    from fsdp_research_model import run_sample
    from fsdp_research_metrics import surface_metrics
    patients, retention = [], []
    for row in (r for r in bundle['rows'] if r['split'] == 'val'):
        if views.digest(row['path']) != row['sha256']:
            raise ValueError('Validation native cache changed')
        case = torch.load(row['path'], map_location='cpu', weights_only=False)
        prediction = np.zeros(case['native_target'].shape, np.uint8)
        best = np.zeros(prediction.shape, np.float32)
        for entry in (e for e in bundle['entries']['val'] if e['case'] == row['case']):
            sample = torch.load(checked_path(root, entry), map_location='cpu', weights_only=False)
            seed = 2026 + int(row['case'].split('_')[-1]) * 100 + entry['label']
            with torch.inference_mode():
                _, outputs = run_sample(model, sample, device, seed)
            native = physical.restore_logits(outputs[5]['refined'][0, 0].float().cpu().numpy(), sample)
            full = physical.xyz(physical.resample(physical.image_xyz(native, sample['native']),
                                                  case['native'], physical.sitk.sitkLinear, -30.))
            take = full > best
            prediction[take], best[take] = entry['label'], full[take]
            retention.append(dict(case=row['case'], label=entry['label'], target_retention=entry['target_retention']))
            del sample, outputs, native, full, take
        patients.append(score_case(case, prediction, bundle['mapping'], surface_metrics))
        if export is not None:
            export.mkdir(parents=True, exist_ok=True)
            physical.sitk.WriteImage(physical.image_xyz(prediction, case['native']),
                                    str(export / f'{row["case"]}_prediction17.nii.gz'), True)
        print(f'Validation {row["case"]}: FSDP Dice={patients[-1]["fsdp"]["volume_dice"]:.4%}', flush=True)
        del case, prediction, best
    if len(patients) != 10:
        raise ValueError('All10validation patients must be scored')
    result = dict(patients=patients, roi_coverage=retention,
        fsdp_volume_dice=float(np.mean([p['fsdp']['volume_dice'] for p in patients])),
        fsdp_surface_dice_1mm=float(np.mean([p['fsdp']['surface_dice_1mm'] for p in patients])),
        other_volume_dice=float(np.mean([p['other_volume_dice'] for p in patients])),
        all17_volume_dice=float(np.mean([p['all17_volume_dice'] for p in patients])))
    for label in FSDP:
        result[bundle['mapping'][str(label)] + '_volume_dice'] = float(np.mean(
            [r['volume_dice'] for p in patients for r in p['classes'] if r['label'] == label]))
    return result


def load_warm_start(model, path, bundle):
    if views.digest(path) != bundle['identity']['source_checkpoint_sha256']:
        raise ValueError('Warm-start checkpoint changed')
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    if checkpoint['config'] != bundle['source_config'] or checkpoint['epoch'] != bundle['source_best_epoch']:
        raise ValueError('Warm-start checkpoint metadata differs')
    model.load_state_dict(checkpoint['model_state_dict'], strict=True)


def train_arm(args, bundle, arm):
    from monai.losses import DiceCELoss
    from train_sam_refine32 import build, set_stage
    from train_fsdp_research import allocator_limit
    from fsdp_research_model import ResearchModel, run_sample
    from train_private_long import accumulation_window, early_stop_update, atomic_save
    root = args.run_dir / arm
    root.mkdir()
    np.random.seed(2026)
    torch.manual_seed(2026)
    device = torch.device(args.device)
    if device.type != 'cuda' or not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise ValueError('Use the original CUDA/BF16 environment')
    allocator_limit(device)
    parameters = bundle['source_parameters']
    original, _ = build(SimpleNamespace(sam_dir=Path(parameters['sam_dir']), checkpoint=Path(parameters['checkpoint'])))
    model = ResearchModel.from_foundation(original, 'history')
    del original
    load_warm_start(model, Path(bundle['source_run']) / 'model_best.pth', bundle)
    model = model.to(device)
    model.amp_dtype = torch.bfloat16
    set_stage(model, 30, 0)
    criterion = DiceCELoss(sigmoid=True, squared_pred=True)
    optimizer = torch.optim.AdamW([
        dict(params=model.sam.parameters(), lr=2e-6),
        dict(params=[p for n, p in model.named_parameters() if not n.startswith('sam.')], lr=2e-5)], weight_decay=1e-4)
    config = dict(arm=arm, epochs=args.epochs, patience_epochs=args.patience, evaluation_every=args.eval_every,
        source=bundle['identity'], cache_sha256=views.digest(args.cache_dir / 'prepared.json'), seed=2026,
        steps_per_epoch=2 * sum(e['label'] not in FSDP for e in bundle['entries']['train']),
        selection='highest validation bilateral native FSDP Volume Dice, threshold0.5; all17exclusive map in both arms',
        optimizer='fresh AdamW; SAM2e-6/CNN2e-5; accumulation4; grad clip1; no optimizer state inheritance',
        trainability={n: p.numel() for n, p in model.named_parameters() if p.requires_grad},
        protocol=bundle['protocol'], test_images_read=False)
    atomic_json(root / 'config.json', config)
    model.eval()
    initial = validate(model, bundle, args.cache_dir, device)
    print(json.dumps(dict(arm=arm, epoch=0, fsdp_volume_dice=initial['fsdp_volume_dice'],
                          other_volume_dice=initial['other_volume_dice'])), flush=True)
    best, best_epoch = initial['fsdp_volume_dice'], 0
    early = dict(anchor=best, last_improvement_epoch=0)
    def save(epoch):
        atomic_save(root / 'model_best.pth', dict(model_state_dict=model.state_dict(), config=config, epoch=epoch))
    save(0)
    atomic_json(root / 'initial_metrics.json', initial)
    history = []
    for epoch in range(1, args.epochs + 1):
        set_stage(model, epoch + 30, 0)
        order = epoch_samples(bundle['entries']['train'], arm, 2026 + epoch)
        counts = Counter(bundle['entries']['train'][i]['label'] for i in order)
        losses, group_losses, updates = [], dict(fsdp=[], other=[]), 0
        optimizer.zero_grad(set_to_none=True)
        for step, index in enumerate(order):
            entry = bundle['entries']['train'][index]
            sample = torch.load(checked_path(args.cache_dir, entry), map_location='cpu', weights_only=False)
            loss, outputs = run_sample(model, sample, device, 2026 + epoch * 10000 + step, criterion, augment=True)
            if not loss.isfinite():
                raise ValueError('Nonfinite loss')
            window, update = accumulation_window(step, len(order), 4)
            (loss / window).backward()
            losses.append(float(loss.detach()))
            group_losses['fsdp' if entry['label'] in FSDP else 'other'].append(losses[-1])
            if update:
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                if not norm.isfinite():
                    raise ValueError('Nonfinite gradients')
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                updates += 1
            if step % 10 == 0 or step + 1 == len(order):
                print(f'{arm} epoch={epoch}/{args.epochs} ROI={step+1}/{len(order)} loss={float(loss):.5f} updates={updates}', flush=True)
            del loss, outputs, sample
        row = dict(epoch=epoch, loss=float(np.mean(losses)), optimizer_updates=updates,
                   fsdp_loss=float(np.mean(group_losses['fsdp'])),
                   other_loss=float(np.mean(group_losses['other'])) if group_losses['other'] else None,
                   class_sample_counts=dict(counts))
        stop = False
        if epoch == 1 or epoch % args.eval_every == 0 or epoch == args.epochs:
            model.eval()
            measured = validate(model, bundle, args.cache_dir, device)
            score = measured['fsdp_volume_dice']
            row['validation'] = measured
            early, stop = early_stop_update(early, score, epoch, args.patience, .001)
            if score > best:
                best, best_epoch = score, epoch
                save(epoch)
        history.append(row)
        atomic_json(root / 'history.json', history)
        atomic_json(root / 'progress.json', dict(complete=False, arm=arm, epoch=epoch,
            best_epoch=best_epoch, best_fsdp_volume_dice=best, latest=row, test_images_read=False))
        print(json.dumps(dict(arm=arm, epoch=epoch, fsdp_loss=row['fsdp_loss'], other_loss=row['other_loss'],
            best_epoch=best_epoch, best_fsdp_volume_dice=best,
            current_fsdp_volume_dice=row.get('validation', {}).get('fsdp_volume_dice'))), flush=True)
        if stop:
            break
    saved = torch.load(root / 'model_best.pth', map_location='cpu', weights_only=False)
    model.load_state_dict(saved['model_state_dict'], strict=True)
    del saved
    model.eval()
    final = validate(model, bundle, args.cache_dir, device, root / 'best_exports')
    if abs(final['fsdp_volume_dice'] - best) > 1e-4:
        raise ValueError('Selected checkpoint did not reproduce FSDP validation Dice')
    result = dict(complete=True, arm=arm, completed_epochs=len(history), planned_epochs=args.epochs,
        stopped_early=len(history) < args.epochs, best_epoch=best_epoch, initial_metrics=initial,
        best_metrics=final, checkpoint_sha256=views.digest(root / 'model_best.pth'), test_images_read=False)
    atomic_json(root / 'summary.json', result)
    atomic_json(root / 'progress.json', result)
    print(json.dumps(dict(complete=True, arm=arm, best_epoch=best_epoch,
                          fsdp_volume_dice=final['fsdp_volume_dice'], other_volume_dice=final['other_volume_dice'])), flush=True)
    del model, optimizer
    torch.cuda.empty_cache()
    return result


def main():
    project = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare', 'train'))
    parser.add_argument('--source-run', type=Path, default=project / 'runs/sam_other_parts_20261127T084702Z_384068')
    parser.add_argument('--source-audit', type=Path, default=project / 'logs/sam_other_parts/sam_other_parts_20261127T084702Z_384068.audit.json')
    parser.add_argument('--manifest', type=Path, default=project / 'data/processed/private/fsdp/manifest.json')
    parser.add_argument('--cache-dir', type=Path, required=True)
    parser.add_argument('--run-dir', type=Path)
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--patience', type=int, default=10)
    parser.add_argument('--eval-every', type=int, default=5)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--cpu-threads', type=int, choices=range(1, 65), default=2)
    args = parser.parse_args()
    if min(args.epochs, args.patience, args.eval_every) < 1:
        parser.error('Epochs, patience and evaluation interval must be positive')
    torch.set_num_threads(args.cpu_threads)
    physical.sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(args.cpu_threads)
    if args.action == 'prepare':
        prepare(args)
        return
    if args.run_dir is None:
        parser.error('--run-dir is required for training')
    bundle = read(args.cache_dir / 'prepared.json')
    if not bundle['complete'] or bundle['test_images_read'] or bundle['labels'] != list(LABELS):
        raise ValueError('A completed17-structure train/val cache is required')
    check_cohort(bundle['rows'])
    if views.digest(Path(__file__)) != bundle['identity']['code_sha256']:
        raise ValueError('Experiment code changed after cache preparation')
    if views.digest(Path(grid_fitting.__file__)) != bundle['identity']['grid_code_sha256']:
        raise ValueError('Grid planning code changed after cache preparation')
    from evaluate_sam_parts_test import frozen_inputs
    _, verified, original_proof, _, _ = frozen_inputs(SimpleNamespace(
        run_dir=args.source_run, audit=args.source_audit, manifest=args.manifest))
    if (args.source_run.resolve() != Path(bundle['source_run']).resolve()
            or verified['checkpoint_sha256'] != bundle['identity']['source_checkpoint_sha256']
            or original_proof['normalization'] != bundle['normalization']
            or views.digest(args.source_audit) != bundle['identity']['source_audit_sha256']):
        raise ValueError('Prepared data no longer matches the frozen warm-start provenance')
    for protected in (args.cache_dir.resolve(), Path(bundle['source_run']).resolve()):
        if args.run_dir.resolve() == protected or args.run_dir.resolve().is_relative_to(protected):
            raise ValueError('Experiment outputs must be outside the cache and frozen source run')
    args.run_dir.mkdir(parents=True, exist_ok=False)
    try:
        results = {arm: train_arm(args, bundle, arm) for arm in ('fsdp_only', 'joint17')}
        delta = results['joint17']['best_metrics']['fsdp_volume_dice'] - results['fsdp_only']['best_metrics']['fsdp_volume_dice']
        atomic_json(args.run_dir / 'comparison.json', dict(complete=True, results=results,
            delta_joint_vs_control_fsdp_volume_dice=delta, test_images_read=False,
            interpretation='Same15structure warm start; same total ROI/update budget per epoch; joint50%FSDP versus control100%FSDP; different FSDP exposure; assisted evaluation'))
        print(json.dumps(dict(complete=True, delta_joint_vs_control_fsdp_volume_dice=delta,
                              comparison=str(args.run_dir / 'comparison.json'))), flush=True)
    except Exception as error:
        atomic_json(args.run_dir / 'failure.json', dict(complete=False, error=str(error), test_images_read=False))
        raise


if __name__ == '__main__':
    main()
