#!/usr/bin/env python3
"""One resumable arm of the frozen-source FSDP continuation workflow."""
import argparse
import copy
import fcntl
import json
from pathlib import Path
import random
import shutil
from types import SimpleNamespace

import numpy as np
import torch

import audit_sam_fsdp_merge as merge
import sam_fsdp_flow_policy as policy
import train_sam_all_parts as original
from sam_parts_test_cache import atomic_json, checked_path


def atomic_checkpoint(path, value):
    temporary = path.with_suffix('.pth.tmp')
    torch.save(value, temporary)
    temporary.replace(path)


def cpu_state(model):
    return {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}


def enable_training(model, stage):
    model.requires_grad_(True)
    stage(model, 30, 0)


def rng_state(device):
    return dict(torch=torch.get_rng_state(), numpy=np.random.get_state(), python=random.getstate(),
                cuda=torch.cuda.get_rng_state_all() if device.type == 'cuda' else None)


def restore_rng(state, device):
    torch.set_rng_state(state['torch'])
    np.random.set_state(state['numpy'])
    random.setstate(state['python'])
    if device.type == 'cuda':
        torch.cuda.set_rng_state_all(state['cuda'])


def verify_plan(plan):
    if plan['code_sha256'] != policy.signature():
        raise ValueError('Workflow implementation changed; use a new workflow directory')
    for name, item in plan['sources'].items():
        if policy.views.digest(Path(item['path'])) != item['sha256']:
            raise ValueError('Frozen workflow source changed: ' + name)
    cache = Path(plan['cache_dir'])
    bundle = original.read(cache / 'prepared.json')
    original.check_cohort(bundle['rows'])
    if (bundle['test_images_read'] or not bundle['complete']
            or bundle['identity']['code_sha256'] != policy.views.digest(Path(original.__file__))
            or bundle['identity']['grid_code_sha256'] != policy.views.digest(Path(original.grid_fitting.__file__))):
        raise ValueError('Frozen53train/10val cache implementation changed')
    from evaluate_sam_parts_test import frozen_inputs
    _, warm, proof, _, _ = frozen_inputs(SimpleNamespace(run_dir=Path(bundle['source_run']),
        audit=Path(plan['sources']['audit']['path']), manifest=Path(plan['sources']['manifest']['path'])))
    if (warm['checkpoint_sha256'] != bundle['identity']['source_checkpoint_sha256']
            or proof['normalization'] != bundle['normalization']):
        raise ValueError('Original source environment/model/data provenance changed')
    return bundle


def fit(root, model, optimizer, config, initial, entries, cache, sampling, device,
        runner, stage, validate, criterion_factory):
    from train_private_long import accumulation_window, early_stop_update
    root.mkdir(parents=True, exist_ok=True)
    config_path = root / 'config.json'
    if config_path.exists() and original.read(config_path) != config:
        raise ValueError('Arm configuration changed during continuation')
    atomic_json(config_path, config)
    summary_path = root / 'summary.json'
    if summary_path.exists():
        summary = original.read(summary_path)
        if (not summary['complete'] or summary['test_images_read']
                or summary['config_sha256'] != policy.views.digest(config_path)
                or policy.views.digest(root / 'model_best.pth') != summary['checkpoint_sha256']
                or any(policy.views.digest(root / 'best_exports' / name) != sha
                       for name, sha in summary['export_sha256'].items())):
            raise ValueError('Completed workflow arm changed')
        return summary
    latest = root / 'model_latest.pth'
    if latest.exists():
        state = torch.load(latest, map_location='cpu', weights_only=False)
        if state['config'] != config:
            raise ValueError('Latest checkpoint configuration differs')
        model.load_state_dict(state['model_state_dict'], strict=True)
        optimizer.load_state_dict(state['optimizer'])
        restore_rng(state['rng'], device)
    else:
        if (root / 'history.json').exists():
            raise ValueError('Epoch history exists without a recoverable latest checkpoint')
        state = dict(config=config, epoch=0, history=[], best_epoch=0,
                     best_metrics=copy.deepcopy(initial), best_model_state_dict=cpu_state(model),
                     early=dict(anchor=initial['fsdp_volume_dice'], last_improvement_epoch=0),
                     training_complete=False, optimizer_updates=0)
        state.update(model_state_dict=cpu_state(model), optimizer=optimizer.state_dict(), rng=rng_state(device))
        atomic_checkpoint(latest, state)
    for epoch in range(state['epoch'] + 1, config['epochs'] + 1):
        if state['training_complete']:
            break
        stage(model, epoch + 30, 0)
        indices = policy.order(entries, sampling, config['recipe'] == 'hard_sampling', 2026 + epoch)
        losses, norms, groups, counts, updates = [], [], dict(fsdp=[], other=[]), {}, 0
        optimizer.zero_grad(set_to_none=True)
        for step, index in enumerate(indices):
            entry = entries[index]
            sample = torch.load(checked_path(cache, entry), map_location='cpu', weights_only=False)
            if sample['case'] != entry['case'] or sample['class_id'] != entry['label']:
                raise ValueError('Training sample identity changed')
            loss, outputs = runner(model, sample, device, 2026 + epoch * 10000 + step,
                criterion_factory(), augment=True, auxiliary_weight=config['auxiliary_weight'])
            if not loss.isfinite():
                raise ValueError('Nonfinite training loss')
            window, update = accumulation_window(step, len(indices), 4)
            (loss / window).backward()
            value = float(loss.detach())
            losses.append(value)
            groups['fsdp' if entry['label'] in (1, 9) else 'other'].append(value)
            key = str(entry['label'])
            counts[key] = counts.get(key, 0) + 1
            if update:
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                if not norm.isfinite():
                    raise ValueError('Nonfinite parameter gradients')
                norms.append(float(norm))
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                updates += 1
            if step % 25 == 0 or step + 1 == len(indices):
                print(f'{config["name"]} epoch={epoch}/{config["epochs"]} '
                      f'ROI={step+1}/{len(indices)} loss={value:.5f} updates={updates}', flush=True)
            del loss, outputs, sample
        row = dict(epoch=epoch, loss=float(np.mean(losses)), optimizer_updates=updates,
                   fsdp_loss=float(np.mean(groups['fsdp'])), other_loss=float(np.mean(groups['other'])),
                   gradient_norm_mean=float(np.mean(norms)), clipped_update_fraction=float(np.mean(np.array(norms) > 1)),
                   class_sample_counts=counts)
        stop = False
        if epoch == 1 or epoch % config['eval_every'] == 0 or epoch == config['epochs']:
            model.eval()
            measured = validate(model)
            score = measured['fsdp_volume_dice']
            row['validation'] = measured
            state['early'], stop = early_stop_update(state['early'], score, epoch, config['patience'], .001)
            if score > state['best_metrics']['fsdp_volume_dice']:
                state.update(best_epoch=epoch, best_metrics=measured, best_model_state_dict=cpu_state(model))
        state['history'].append(row)
        state.update(epoch=epoch, training_complete=bool(stop or epoch == config['epochs']),
                     optimizer_updates=state['optimizer_updates'] + updates,
                     model_state_dict=cpu_state(model), optimizer=optimizer.state_dict(), rng=rng_state(device))
        if shutil.disk_usage(root).free < 12 * 2**30 + 2 * latest.stat().st_size:
            raise ValueError('Insufficient space for atomic checkpoint; preserve12GiBfree')
        atomic_checkpoint(latest, state)
        atomic_json(root / 'history.json', state['history'])
        atomic_json(root / 'progress.json', dict(complete=False, stage='training', epoch=epoch,
                    best_epoch=state['best_epoch'], best_fsdp_dice=state['best_metrics']['fsdp_volume_dice'],
                    optimizer_updates=state['optimizer_updates'], test_images_read=False))
        print(json.dumps(dict(arm=config['name'], epoch=epoch, best_epoch=state['best_epoch'],
                              best_fsdp_dice=state['best_metrics']['fsdp_volume_dice'])), flush=True)
    model.load_state_dict(state['best_model_state_dict'], strict=True)
    model.eval()
    best_path = root / 'model_best.pth'
    atomic_checkpoint(best_path, dict(model_state_dict=state['best_model_state_dict'], config=config,
                                     epoch=state['best_epoch']))
    final = validate(model, root / 'best_exports')
    for key in ('fsdp_volume_dice', 'other_volume_dice', 'all17_volume_dice'):
        if abs(final[key] - state['best_metrics'][key]) > 1e-4:
            raise ValueError('Best checkpoint validation metrics failed reproduction: ' + key)
    exports = {p.name: policy.views.digest(p) for p in (root / 'best_exports').glob('*_prediction17.nii.gz')}
    if len(exports) != 10:
        raise ValueError('Expected native prediction exports for all10validation patients')
    summary = dict(complete=True, name=config['name'], completed_epochs=state['epoch'],
        planned_epochs=config['epochs'], stopped_early=state['epoch'] < config['epochs'], best_epoch=state['best_epoch'],
        initial_metrics=initial, best_metrics=final, optimizer_updates=state['optimizer_updates'],
        checkpoint_sha256=policy.views.digest(best_path), config_sha256=policy.views.digest(config_path),
        export_sha256=exports, test_images_read=False, threshold_fixed=.5, oracle_points_per_present_class=5)
    atomic_json(summary_path, summary)
    atomic_json(root / 'progress.json', summary)
    return summary


def train(args):
    from monai.losses import DiceCELoss, DiceLoss
    from fsdp_research_model import run_sample
    from train_sam_refine32 import set_stage
    from train_fsdp_research import allocator_limit
    plan = original.read(args.plan)
    bundle = verify_plan(plan)
    source = Path(plan['source_run']) / 'joint17'
    source_summary, source_config = original.read(source / 'summary.json'), original.read(source / 'config.json')
    device = torch.device(args.device)
    if device.type != 'cuda' or not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise ValueError('Use the original CUDA/BF16 environment')
    allocator_limit(device)
    model = merge.load_model(bundle, source, source_summary, source_config, device)
    initial = source_summary['best_metrics']
    start_sha = source_summary['checkpoint_sha256']
    if args.start_dir is not None:
        candidate = original.read(args.start_dir / 'summary.json')
        if (not candidate['complete'] or candidate['test_images_read']
                or policy.views.digest(args.start_dir / 'model_best.pth') != candidate['checkpoint_sha256']
                or original.read(args.start_dir / 'config.json')['plan_sha256'] != policy.views.digest(args.plan)):
            raise ValueError('Selected continuation source changed')
        saved = torch.load(args.start_dir / 'model_best.pth', map_location='cpu', weights_only=False)
        if saved['config'] != original.read(args.start_dir / 'config.json') or saved['epoch'] != candidate['best_epoch']:
            raise ValueError('Selected continuation checkpoint config/epoch differs')
        model.load_state_dict(saved['model_state_dict'], strict=True)
        del saved
        initial, start_sha = candidate['best_metrics'], candidate['checkpoint_sha256']
    enable_training(model, set_stage)
    config = dict(name=args.name, recipe=args.recipe, epochs=args.epochs, patience=args.patience,
                  eval_every=3, plan_sha256=policy.views.digest(args.plan), code_sha256=policy.signature(),
                  initial_checkpoint_sha256=start_sha, auxiliary_weight=.1 if args.recipe == 'context01' else .25,
                  sam_lr=1e-6 if args.start_dir else 2e-6, head_lr=1e-5 if args.start_dir else 2e-5,
                  steps_per_epoch=2 * sum(e['label'] not in (1,9) for e in bundle['entries']['train']),
                  trainability={name: p.numel() for name, p in model.named_parameters() if p.requires_grad},
                  precision='CUDA BF16', seed=2026, threshold_fixed=.5,
                  protocol='53train/10val; GTROI+5oracle points; original fixed cache; joint1:1FSDP/aux; no test',
                  optimizer='Fresh AdamW at stage start; accumulation4; gradient clip1; exact epoch-boundary resume')
    optimizer = torch.optim.AdamW([
        dict(params=model.sam.parameters(), lr=config['sam_lr']),
        dict(params=[p for name, p in model.named_parameters() if not name.startswith('sam.')], lr=config['head_lr'])],
        weight_decay=1e-4)
    def criterion():
        base = DiceCELoss(sigmoid=True, squared_pred=True)
        if args.recipe != 'error_loss':
            return base
        return policy.DetailLoss(base, DiceLoss(sigmoid=True, squared_pred=True),
            plan['sampling']['positive_bce_weight'], plan['sampling']['negative_bce_weight'])
    def validate(current, export=None):
        return original.validate(current, bundle, Path(plan['cache_dir']), device, export)
    return fit(args.output, model, optimizer, config, initial, bundle['entries']['train'], Path(plan['cache_dir']),
               plan['sampling'], device, run_sample, set_stage, validate, criterion)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--name', required=True)
    parser.add_argument('--recipe', choices=policy.ARMS, required=True)
    parser.add_argument('--epochs', type=int, required=True)
    parser.add_argument('--patience', type=int, default=6)
    parser.add_argument('--start-dir', type=Path)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    if args.epochs < 1 or args.patience < 1:
        parser.error('Epoch budget/patience must be positive')
    for name in ('plan', 'output', 'start_dir'):
        if getattr(args, name) is not None:
            setattr(args, name, getattr(args, name).expanduser().resolve())
    plan = original.read(args.plan)
    expected_root = args.plan.parent / 'arms'
    if not args.output.is_relative_to(expected_root) or args.output == expected_root:
        raise ValueError('Arm outputs must be inside this new workflow/arms directory')
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    original.physical.sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(2)
    with (args.output / 'train.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            print(json.dumps(train(args)), flush=True)
        except Exception as error:
            atomic_json(args.output / 'failure.json', dict(complete=False, error=str(error), test_images_read=False))
            raise


if __name__ == '__main__':
    main()
