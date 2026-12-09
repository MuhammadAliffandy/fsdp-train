#!/usr/bin/env python3
"""Compare broader encoder adaptation and a gated SAM prior from the best completed flow."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import sam_fsdp_capacity as capacity
import train_sam_fsdp_capacity as worker
import train_sam_fsdp_flow as engine
import run_sam_fsdp_flow as previous
import sam_fsdp_flow_policy as policy
from sam_parts_test_cache import atomic_json

read = capacity.original.read
digest = capacity.original.views.digest


def prepare_source(args):
    report = read(args.source_flow/'summary.json')
    legacy_path = args.source_flow/'plan.json'
    legacy = read(legacy_path)
    bundle = engine.verify_plan(legacy)
    if not report['complete'] or report['test_images_read'] or report['plan_sha256'] != digest(legacy_path):
        raise ValueError('Expected the completed frozen FSDP flow')
    name = report['selected_arm']
    if name in report['results']:
        warm = args.source_flow/'arms'/name
        selected = previous.completed_arm(warm,legacy_path)
        kind = 'flow'
    else:
        warm = Path(legacy['source_run'])/'joint17'
        selected,kind = read(warm/'summary.json'),'original'
    if (Path(report['selected_directory']).resolve() != warm.resolve()
            or selected['checkpoint_sha256'] != report['selected_checkpoint_sha256']
            or digest(warm/'model_best.pth') != selected['checkpoint_sha256']):
        raise ValueError('Selected warm source/checkpoint identity differs')
    for protected in (args.source_flow,Path(legacy['source_run']),Path(legacy['cache_dir']),Path(bundle['source_run'])):
        if args.output == protected or args.output.is_relative_to(protected) or protected.is_relative_to(args.output):
            raise ValueError('Capacity workflow must be separate from frozen sources')
    files = dict(legacy_plan=legacy_path,legacy_report=args.source_flow/'summary.json',
                 warm_checkpoint=warm/'model_best.pth',warm_summary=warm/'summary.json',warm_config=warm/'config.json')
    return dict(schema=1,code_sha256=capacity.signature(),legacy_plan=str(legacy_path),warm_dir=str(warm),warm_kind=kind,
        cache_dir=legacy['cache_dir'],warm_checkpoint_sha256=selected['checkpoint_sha256'],
        files={name:dict(path=str(path),sha256=digest(path)) for name,path in files.items()},
        probe_epochs=args.probe_epochs,continuation_epochs=args.continuation_epochs,minimum_gain=.001,
        maximum_other_drop=.02,allocator_gib=32,target_volume_dice=.8,test_images_read=False)


def stage_command(args,source_path,action,output,plan_path=None,name=None,mode='last2',epochs=None,start=None):
    command = [sys.executable,'-u',str(Path(__file__).with_name('train_sam_fsdp_capacity.py')),action,
               '--source',str(source_path),'--output',str(output),'--mode',mode,'--device','cuda:0']
    if plan_path is not None: command.extend(['--plan',str(plan_path)])
    if name is not None: command.extend(['--name',name])
    if epochs is not None: command.extend(['--epochs',str(epochs)])
    if start is not None: command.extend(['--start-dir',str(start)])
    return command


def write_report(root,results,source,selected,directory,bundle):
    previous.report_files(root,results,source,selected,directory,bundle)
    import matplotlib.pyplot as plt
    import audit_sam_fsdp_merge as merge
    rows = [dict(arm='source_best_flow',fsdp_volume_dice=source['fsdp_volume_dice'],
                 other_volume_dice=source['other_volume_dice'],delta_vs_source=0.,completed_epochs=0)]
    rows.extend(dict(arm=name,fsdp_volume_dice=r['best_metrics']['fsdp_volume_dice'],
        other_volume_dice=r['best_metrics']['other_volume_dice'],
        delta_vs_source=r['best_metrics']['fsdp_volume_dice']-source['fsdp_volume_dice'],
        completed_epochs=r['completed_epochs']) for name,r in results.items())
    merge.write_csv(root/'comparison.csv',rows)
    fig,ax = plt.subplots(figsize=(10,5))
    ax.bar([r['arm'] for r in rows],[100*r['fsdp_volume_dice'] for r in rows],color='#28749d')
    ax.axhline(80,color='#aa4b30',linestyle='--',label='Development target80%')
    ax.set(ylabel='Validation FSDP Volume Dice (%)',ylim=(0,100),title='Layer capacity; native GT-assisted five-point evaluation')
    ax.tick_params(axis='x',rotation=15); ax.legend(); fig.tight_layout()
    fig.savefig(root/'comparison.png',dpi=140); plt.close(fig)


def execute(args):
    source = prepare_source(args)
    args.output.mkdir(parents=True,exist_ok=True)
    with (args.output/'workflow.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        source_path = args.output/'source.json'
        if source_path.exists() and read(source_path) != source:
            raise ValueError('Capacity source/code/budget changed; choose a separate output')
        atomic_json(source_path,source)
        args.source_verified = True
        if (args.output/'summary.json').exists():
            report = read(args.output/'summary.json')
            if not report['complete'] or report['test_images_read'] or report['source_sha256'] != digest(source_path):
                raise ValueError('Completed capacity report identity changed')
            worker.verify_source(source_path)
            for name,sha in report['arm_summary_sha256'].items():
                if digest(args.output/'arms'/name/'summary.json') != sha:
                    raise ValueError('Completed capacity arm summary changed')
                previous.completed_arm(args.output/'arms'/name,args.output/'plan.json')
            print(json.dumps({k:v for k,v in report.items() if k not in ('results','selected_metrics','source_metrics')},indent=2),flush=True)
            return
        if shutil.disk_usage(args.output).free < 12*2**30 + 16*(Path(source['warm_dir'])/'model_best.pth').stat().st_size:
            raise ValueError('Insufficient space for capacity checkpoints and native exports; no source files removed')
        gpu = os.environ.get('GPU_ID','auto')
        selector = [sys.executable,str(Path(__file__).with_name('fsdp_research_gpu.py')),'--gpu-id',gpu,
            '--exclude',os.environ.get('EXCLUDE_GPU_IDS','' if gpu=='0' else '0'),'--output',str(args.output/'gpu.json'),
            '--min-free-gib','48','--memory-budget-gib','32','--reserve-gib','16']
        if os.environ.get('ALLOW_GPU_SHARING','0')=='1': selector.append('--allow-sharing')
        selection = subprocess.run(selector,capture_output=True,text=True)
        print(selection.stderr,end='',flush=True)
        if selection.returncode:
            raise ValueError('No eligible GPU; preflight retained; manually rerun when capacity is available')
        env = {**os.environ,'CUDA_VISIBLE_DEVICES':selection.stdout.strip(),'FSDP_RESEARCH_GPU_MEMORY_GIB':'32'}
        audit_dir = args.output/'source_eval'
        previous.child(stage_command(args,source_path,'audit',audit_dir),args.output,'source_best_train_val',env)
        audit = read(audit_dir/'summary.json')
        if not audit['complete'] or audit['test_images_read'] or audit['checkpoint_sha256'] != source['warm_checkpoint_sha256']:
            raise ValueError('Current best train/validation audit incomplete')
        plan = dict(source_sha256=digest(source_path),source_fit_sha256=digest(audit_dir/'summary.json'),
                    code_sha256=capacity.signature(),audit_dir=str(audit_dir),sampling=worker.train_only_sampling(audit['train']),
                    probe_epochs=args.probe_epochs,continuation_epochs=args.continuation_epochs,test_images_read=False)
        plan_path = args.output/'plan.json'
        if plan_path.exists() and read(plan_path) != plan:
            raise ValueError('Capacity training-only plan changed')
        atomic_json(plan_path,plan)
        results = {}
        def arm(name,mode,epochs,start=None):
            worker.verify_source(source_path)
            path = args.output/'arms'/name
            if not (path/'summary.json').exists():
                previous.child(stage_command(args,source_path,'train',path,plan_path,name,mode,epochs,start),
                               args.output,'capacity_'+name,env)
            result = previous.completed_arm(path,plan_path)
            config = read(path/'config.json')
            if config['capacity_mode'] != mode or config['epochs'] != epochs:
                raise ValueError('Completed capacity mode/budget changed')
            results[name] = result
        for mode in capacity.MODES:
            arm(mode,mode,args.probe_epochs)
        winner = policy.select(results,audit['val'],source['minimum_gain'],source['maximum_other_drop'])
        if winner is not None and args.continuation_epochs:
            arm('continuation',winner,args.continuation_epochs,args.output/'arms'/winner)
        winner = policy.select(results,audit['val'],source['minimum_gain'],source['maximum_other_drop'])
        if winner is not None:
            selected = results[winner]
            directory = args.output/'arms'/winner
            mode = read(directory/'config.json')['capacity_mode']
            previous.child(stage_command(args,source_path,'score',args.output/'selected_eval',plan_path,mode=mode,start=directory),
                           args.output,'selected_best_train_val',env)
            selected_fit = read(args.output/'selected_eval/summary.json')
            if not selected_fit['complete'] or selected_fit['checkpoint_sha256'] != selected['checkpoint_sha256']:
                raise ValueError('Selected checkpoint train/validation audit differs')
            latest = read(directory/'history.json')[-1].get('validation')
        else:
            selected = dict(best_metrics=audit['val'],completed_epochs=0,checkpoint_sha256=source['warm_checkpoint_sha256'])
            directory,selected_fit,latest = audit_dir,audit,None
        _,bundle,_ = worker.verify_source(source_path)
        write_report(args.output,results,audit['val'],selected,directory,bundle)
        atomic_json(args.output/'selected_fit.json',selected_fit)
        report = dict(complete=True,target_volume_dice=.8,target_achieved=selected['best_metrics']['fsdp_volume_dice']>=.8,
            selected_arm=winner or 'source_best_flow',selected_directory=str(directory),
            selected_checkpoint_sha256=selected['checkpoint_sha256'],source_checkpoint_sha256=source['warm_checkpoint_sha256'],
            source_metrics=audit['val'],selected_metrics=selected['best_metrics'],latest_selected_stage_validation=latest,
            source_train_dice=audit['train']['fsdp_volume_dice'],selected_train_dice=selected_fit['train']['fsdp_volume_dice'],
            results=results,arm_summary_sha256={name:digest(args.output/'arms'/name/'summary.json') for name in results},
            source_sha256=digest(source_path),plan_sha256=digest(plan_path),train_patients=53,validation_patients=10,
            optimizer_updates=sum(r['optimizer_updates'] for r in results.values()),test_images_read=False,
            interpretation='Exploratory native GTROI+5points validation, not automatic localization/test performance. '
                           'New modes start identically from previous selected best; source retained without eligible gain.')
        atomic_json(args.output/'summary.json',report)
        atomic_json(args.output/'progress.json',dict(complete=True,stage='complete',selected_arm=report['selected_arm'],test_images_read=False))
        print(json.dumps({k:v for k,v in report.items() if k not in ('results','selected_metrics','source_metrics','latest_selected_stage_validation')},indent=2),flush=True)


def main():
    project = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-flow',type=Path,default=project/'runs/sam_fsdp_flow_v1')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--probe-epochs',type=int,default=18)
    parser.add_argument('--continuation-epochs',type=int,default=24)
    args = parser.parse_args()
    args.source_flow,args.output = args.source_flow.expanduser().resolve(),args.output.expanduser().resolve()
    if args.probe_epochs<1 or args.continuation_epochs<0: parser.error('Invalid bounded epoch budgets')
    try:
        execute(args)
    except Exception as error:
        if getattr(args,'source_verified',False):
            atomic_json(args.output/'failure.json',dict(complete=False,error=str(error),test_images_read=False))
        raise


if __name__ == '__main__': main()
