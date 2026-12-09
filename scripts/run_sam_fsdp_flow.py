#!/usr/bin/env python3
"""Audit, run matched short studies, conditionally continue, and report FSDP results."""
import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys

import sam_fsdp_flow_policy as policy
import train_sam_all_parts as original
from sam_parts_test_cache import atomic_json


def identity(pid):
    try:
        fields = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()
        return 'proc:' + fields[19]
    except (OSError, IndexError):
        try:
            result = subprocess.run(['ps', '-p', str(pid), '-o', 'lstart='], capture_output=True, text=True)
            return result.stdout.strip() if result.returncode == 0 else None
        except OSError:
            return None


def child(command, root, stage, env):
    record = root / 'active_child.json'
    if record.exists():
        previous = original.read(record)
        if previous.get('returncode') is None:
            current = identity(previous['pid'])
            if current and current == previous.get('identity'):
                raise ValueError('A previous workflow child is still running; no duplicate launch')
            if current is None:
                try:
                    os.kill(previous['pid'], 0)
                except ProcessLookupError:
                    pass
                else:
                    raise ValueError('Previous child PID still exists; inspect before continuing')
    atomic_json(root / 'progress.json', dict(complete=False, stage=stage, test_images_read=False,
                                           updated_utc=datetime.now(timezone.utc).isoformat()))
    print(f'FLOW STAGE: {stage}', flush=True)
    process = subprocess.Popen(command, env=env)
    entry = dict(pid=process.pid, identity=identity(process.pid), command=command, stage=stage, returncode=None)
    atomic_json(record, entry)
    def forward(number, frame):
        if process.poll() is None:
            process.send_signal(number)
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            pass
        raise SystemExit(128 + number)
    handlers = {number: signal.signal(number, forward) for number in (signal.SIGTERM, signal.SIGINT)}
    try:
        code = process.wait()
    finally:
        entry['returncode'] = process.poll()
        atomic_json(record, entry)
        for number, handler in handlers.items():
            signal.signal(number, handler)
    if code != 0:
        raise RuntimeError(f'{stage} failed returncode={code}; no subsequent stage launched')


def common_quality(args):
    return [sys.executable, '-u', str(Path(__file__).with_name('audit_sam_fsdp_quality.py')),
            '--run-dir', str(args.source_run), '--cache-dir', str(args.cache_dir), '--merge-dir', str(args.merge_dir),
            '--output', str(args.quality_dir), '--source-audit', str(args.source_audit), '--manifest', str(args.manifest), '--resume']


def build_plan(args):
    bundle = original.read(args.cache_dir / 'prepared.json')
    sampling = policy.make_plan(args.quality_dir, bundle)
    files = dict(cache=args.cache_dir / 'prepared.json', quality=args.quality_dir / 'summary.json',
                 quality_contract=args.quality_dir / 'contract.json', merge=args.merge_dir / 'summary.json',
                 audit=args.source_audit, manifest=args.manifest)
    for arm in ('fsdp_only', 'joint17'):
        for name in ('model_best.pth', 'config.json', 'summary.json'):
            files[arm + '/' + name] = args.source_run / arm / name
    for index in range(1, 11):
        files[f'source_export/val_{index:02d}'] = args.source_run / 'joint17/best_exports' / f'val_{index:02d}_prediction17.nii.gz'
    for row in bundle['rows']:
        if row['split'] == 'train':
            files['train_quality/' + row['case']] = args.quality_dir / 'joint17' / f'{row["case"]}.json'
    return dict(schema=1, code_sha256=policy.signature(), source_run=str(args.source_run), cache_dir=str(args.cache_dir),
        sources={name: dict(path=str(path), sha256=policy.views.digest(path)) for name, path in files.items()},
        sampling=sampling, probe_epochs=args.probe_epochs, continuation_epochs=args.continuation_epochs,
        patience=6, minimum_gain=.001, maximum_other_drop=.02, target_volume_dice=.8,
        arms=list(policy.ARMS), source_arm='joint17', test_images_read=False,
        protocol='Matched new joint recipes: same initialization/LR/ROI budget cap/FSDP dose; one variable differs per probe. '
                 'Different early stopping can change completed updates. No test evaluation or automatic localization.')


def completed_arm(path, plan_path):
    result = original.read(path / 'summary.json')
    config = original.read(path / 'config.json')
    if (not result['complete'] or result['test_images_read'] or config['plan_sha256'] != policy.views.digest(plan_path)
            or result['config_sha256'] != policy.views.digest(path / 'config.json')
            or result['checkpoint_sha256'] != policy.views.digest(path / 'model_best.pth')
            or any(policy.views.digest(path / 'best_exports' / name) != sha for name, sha in result['export_sha256'].items())):
        raise ValueError('Completed arm contract/checkpoint/exports changed')
    return result


def report_files(root, results, source, selected, selected_dir, bundle):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    import torch
    from matplotlib.patches import Patch
    rows = [dict(arm='source_joint17', fsdp_volume_dice=source['fsdp_volume_dice'],
                 other_volume_dice=source['other_volume_dice'], delta_vs_source=0., completed_epochs=0)]
    for name, result in results.items():
        metrics = result['best_metrics']
        rows.append(dict(arm=name, fsdp_volume_dice=metrics['fsdp_volume_dice'],
            other_volume_dice=metrics['other_volume_dice'], delta_vs_source=metrics['fsdp_volume_dice'] - source['fsdp_volume_dice'],
            completed_epochs=result['completed_epochs']))
    import audit_sam_fsdp_merge as merge
    merge.write_csv(root / 'comparison.csv', rows)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar([r['arm'] for r in rows], [100 * r['fsdp_volume_dice'] for r in rows], color='#28749d')
    ax.axhline(80, color='#aa4b30', linestyle='--', label='Development target80%')
    ax.set(ylabel='Validation FSDP Volume Dice (%)', ylim=(0, 100), title='GT-assisted segmentation; five points per present class')
    ax.tick_params(axis='x', rotation=15)
    ax.legend()
    fig.tight_layout()
    fig.savefig(root / 'comparison.png', dpi=140)
    plt.close(fig)
    patients = selected['best_metrics']['patients']
    merge.write_csv(root / 'selected_val_patients.csv', [dict(case=p['case'], **p['fsdp']) for p in patients])
    merge.write_csv(root / 'selected_val_sides.csv', [row for p in patients for row in p['classes'] if row['label'] in (1, 9)])
    for patient in sorted(patients, key=lambda p: p['fsdp']['volume_dice'])[:3]:
        row = next(r for r in bundle['rows'] if r['case'] == patient['case'] and r['split'] == 'val')
        if policy.views.digest(row['path']) != row['sha256']:
            raise ValueError('Native validation cache changed before rendering')
        case = torch.load(row['path'], map_location='cpu', weights_only=False)
        prediction = original.physical.xyz(original.physical.sitk.ReadImage(str(selected_dir / 'best_exports' / f'{row["case"]}_prediction17.nii.gz')))
        truth = case['native_target']
        truth, prediction = [np.where(np.isin(a, (1, 9)), a, 0) for a in (truth, prediction)]
        current = original.binary_metrics(truth > 0, prediction > 0, case['native']['spacing'], lambda *a: {})
        if any(current[key] != patient['fsdp'][key] for key in ('tp', 'fp', 'fn')):
            raise ValueError('Selected export does not reproduce patient confusion counts')
        fig, axes = plt.subplots(3, 4, figsize=(14, 10))
        for index, axis in enumerate((2, 1, 0)):
            plane = int(np.argmax((truth > 0).sum(axis=tuple(k for k in range(3) if k != axis))))
            ct, gt, pred = [np.take(a, plane, axis=axis).T for a in (case['raw_native'], truth, prediction)]
            spacing = np.delete(case['native']['spacing'], axis)
            aspect = spacing[1] / spacing[0]
            points = np.argwhere((gt > 0) | (pred > 0))
            margin = np.ceil(5 / spacing[::-1]).astype(int)
            low = np.maximum(0, points.min(0) - margin)
            high = np.minimum(gt.shape, points.max(0) + margin + 1)
            for col, ax in enumerate(axes[index]):
                ax.imshow(ct, cmap='gray', vmin=-1200, vmax=1200, origin='lower', aspect=aspect)
                rgba = np.zeros((*gt.shape, 4))
                if col in (1, 2):
                    mask = gt if col == 1 else pred
                    rgba[mask == 1], rgba[mask == 9] = [.15,.7,.35,.6], [1.,.55,.1,.6]
                elif col == 3:
                    rgba[(gt > 0) & (gt == pred)] = [.15,.7,.35,.7]
                    rgba[(gt == 0) & (pred > 0)] = [.85,.2,.6,.7]
                    rgba[(gt > 0) & (pred == 0)] = [.1,.7,.9,.7]
                    rgba[(gt > 0) & (pred > 0) & (gt != pred)] = [1.,.75,.1,.7]
                ax.imshow(rgba, origin='lower', aspect=aspect, interpolation='nearest')
                ax.set_xlim(low[1] - .5, high[1] - .5)
                ax.set_ylim(low[0] - .5, high[0] - .5)
                ax.set_xticks([]); ax.set_yticks([])
                if index == 0:
                    ax.set_title(('Native CT', 'CT + GT', 'CT + prediction', 'CT + errors')[col])
                if col == 0:
                    ax.set_ylabel(f'Native {"XYZ"[axis]}={plane}')
        fig.suptitle(f'{row["case"]}: final17-map FSDP Dice {current["volume_dice"]:.2%}; '
                     f'precision {current["precision"]:.2%}; recall {current["recall"]:.2%}')
        fig.legend(handles=[Patch(color=c, label=n) for c, n in (
            ('#26b359','RFSDP / correct class'), ('#ff8c1a','LFSDP'), ('#d93399','False positive'),
            ('#1ab3e6','False negative'), ('#ffbf1a','Wrong side'))], loc='lower center', ncol=5, frameon=False)
        fig.text(.5,.045,'GTROI +5oracle points per present class; validation only; maximum-GT-area native index planes.\n'
                 'Native spacing preserved; display window[-1200,1200]; three lowest-Dice patients shown.', ha='center', fontsize=8)
        fig.subplots_adjust(top=.91,bottom=.1,hspace=.07,wspace=.03)
        fig.savefig(root / f'{row["case"]}_review.png', dpi=120)
        plt.close(fig)


def execute(args):
    from train_sam_fsdp_flow import verify_plan
    for protected in (args.source_run, args.cache_dir, args.merge_dir, args.quality_dir):
        if args.output == protected or args.output.is_relative_to(protected) or protected.is_relative_to(args.output):
            raise ValueError('Workflow must be separate from frozen sources and the quality audit')
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / 'workflow.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        request = dict(source_run=str(args.source_run), cache_dir=str(args.cache_dir), merge_dir=str(args.merge_dir),
                       quality_dir=str(args.quality_dir), source_audit=str(args.source_audit), manifest=str(args.manifest),
                       probe_epochs=args.probe_epochs, continuation_epochs=args.continuation_epochs, code_sha256=policy.signature())
        request_path = args.output / 'request.json'
        if request_path.exists() and original.read(request_path) != request:
            raise ValueError('Workflow request changed; choose a new SAM_FLOW_OUTPUT_DIR')
        atomic_json(request_path, request)
        args.request_verified = True
        cpu_env = {**os.environ, 'CUDA_VISIBLE_DEVICES': ''}
        child(common_quality(args) + ['--phase', 'validation'], args.output, 'quality_validation_cpu', cpu_env)
        plan_path = args.output / 'plan.json'
        if (args.output / 'summary.json').exists():
            plan = original.read(plan_path)
            verify_plan(plan)
            report = original.read(args.output / 'summary.json')
            if (not report['complete'] or report['test_images_read']
                    or report['plan_sha256'] != policy.views.digest(plan_path)):
                raise ValueError('Completed workflow report contract changed')
            for name, sha in report['arm_summary_sha256'].items():
                if policy.views.digest(args.output / 'arms' / name / 'summary.json') != sha:
                    raise ValueError('Completed workflow summary changed')
                completed_arm(args.output / 'arms' / name, plan_path)
            print(json.dumps(report, indent=2), flush=True)
            return
        gpu_request = os.environ.get('GPU_ID', 'auto')
        exclude = os.environ.get('EXCLUDE_GPU_IDS', '' if gpu_request == '0' else '0')
        selector = [sys.executable, str(Path(__file__).with_name('fsdp_research_gpu.py')), '--gpu-id', gpu_request,
                    '--exclude', exclude, '--output', str(args.output / 'gpu.json'),
                    '--min-free-gib', '48', '--memory-budget-gib', '24', '--reserve-gib', '16']
        if os.environ.get('ALLOW_GPU_SHARING', '0') == '1':
            selector.append('--allow-sharing')
        selection = subprocess.run(selector, capture_output=True, text=True)
        print(selection.stderr, end='', flush=True)
        if selection.returncode:
            raise ValueError('No eligible GPU; CPU results retained; manually rerun the same flow when available')
        gpu_env = {**os.environ, 'CUDA_VISIBLE_DEVICES': selection.stdout.strip(), 'FSDP_RESEARCH_GPU_MEMORY_GIB': '24'}
        child(common_quality(args) + ['--phase', 'train', '--device', 'cuda:0'], args.output, 'quality_train_inference', gpu_env)
        plan = build_plan(args)
        if plan_path.exists() and original.read(plan_path) != plan:
            raise ValueError('Training-only plan changed during continuation')
        atomic_json(plan_path, plan)
        bundle = verify_plan(plan)
        if shutil.disk_usage(args.output).free < 12 * 2**30 + 12 * (args.source_run / 'joint17/model_best.pth').stat().st_size:
            raise ValueError('Insufficient output space for four arms and atomic checkpoints; no files removed')
        results, skipped = {}, {}
        source = original.read(args.source_run / 'joint17/summary.json')
        def arm(name, recipe, epochs, start=None):
            verify_plan(plan)
            command = [sys.executable, '-u', str(Path(__file__).with_name('train_sam_fsdp_flow.py')),
                '--plan', str(plan_path), '--output', str(args.output / 'arms' / name), '--name', name,
                '--recipe', recipe, '--epochs', str(epochs), '--patience', str(plan['patience']), '--device', 'cuda:0']
            if start is not None:
                command.extend(['--start-dir', str(start)])
            child(command, args.output, 'training_' + name, gpu_env)
            results[name] = completed_arm(args.output / 'arms' / name, plan_path)
        for name in plan['arms']:
            if name == 'error_loss' and plan['sampling']['positive_bce_weight'] == plan['sampling']['negative_bce_weight'] == 1.:
                skipped[name] = 'Train FP/FN ratio is within1.25; planned loss equals control, so no duplicate training'
                continue
            arm(name, name, args.probe_epochs)
        winner = policy.select(results, source['best_metrics'], plan['minimum_gain'], plan['maximum_other_drop'])
        if winner is not None and args.continuation_epochs:
            arm('continuation', winner, args.continuation_epochs, args.output / 'arms' / winner)
        winner = policy.select(results, source['best_metrics'], plan['minimum_gain'], plan['maximum_other_drop'])
        selected_dir = args.output / 'arms' / winner if winner else args.source_run / 'joint17'
        selected = results[winner] if winner else source
        report_files(args.output, results, source['best_metrics'], selected, selected_dir, bundle)
        report = dict(complete=True, target_volume_dice=.8,
            target_achieved=selected['best_metrics']['fsdp_volume_dice'] >= .8,
            selected_arm=winner or 'source_joint17', selected_directory=str(selected_dir),
            selected_checkpoint_sha256=selected['checkpoint_sha256'], selected_metrics=selected['best_metrics'],
            source_metrics=source['best_metrics'], results=results, skipped=skipped,
            arm_summary_sha256={name: policy.views.digest(args.output / 'arms' / name / 'summary.json') for name in results},
            plan_sha256=policy.views.digest(plan_path), test_images_read=False,
            train_patients=53, validation_patients=10,
            optimizer_updates=sum(result['optimizer_updates'] for result in results.values()),
            interpretation='Exploratory repeatedly inspected validation; assisted GTROI+5points; no test claim. '
                           'Source remains selected unless a candidate gains>0.1ppFSDP with <=2ppother-structure decline.')
        atomic_json(args.output / 'summary.json', report)
        atomic_json(args.output / 'progress.json', dict(complete=True, stage='complete', selected_arm=report['selected_arm'],
                    target_achieved=report['target_achieved'], test_images_read=False))
        print(json.dumps({k: v for k, v in report.items() if k not in ('results', 'selected_metrics', 'source_metrics')}, indent=2), flush=True)


def main():
    project = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--merge-dir', type=Path, required=True)
    parser.add_argument('--source-run', type=Path, default=project / 'runs/sam_all_parts_20261207T125308Z_826462')
    parser.add_argument('--cache-dir', type=Path, default=project / 'outputs/private/sam_all_parts_cache_v1')
    parser.add_argument('--quality-dir', type=Path, default=project / 'outputs/private/sam_fsdp_quality_sam_all_parts_20261207T125308Z_826462_v1')
    parser.add_argument('--source-audit', type=Path, default=project / 'logs/sam_other_parts/sam_other_parts_20261127T084702Z_384068.audit.json')
    parser.add_argument('--manifest', type=Path, default=project / 'data/processed/private/fsdp/manifest.json')
    parser.add_argument('--probe-epochs', type=int, default=12)
    parser.add_argument('--continuation-epochs', type=int, default=24)
    args = parser.parse_args()
    if args.probe_epochs < 1 or args.continuation_epochs < 0:
        parser.error('Invalid bounded epoch budgets')
    for name, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, name, value.expanduser().resolve())
    try:
        execute(args)
    except Exception as error:
        if getattr(args, 'request_verified', False):
            atomic_json(args.output / 'failure.json', dict(complete=False, error=str(error), test_images_read=False))
        raise


if __name__ == '__main__':
    main()
