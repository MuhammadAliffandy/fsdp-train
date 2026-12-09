#!/usr/bin/env python3
"""Frozen-source evaluation or resumable layer-capacity training stage."""
import argparse
import fcntl
import json
from pathlib import Path

import numpy as np
import torch

import sam_fsdp_capacity as capacity
import sam_fsdp_flow_policy as sampling_policy
import train_sam_fsdp_flow as engine
import run_sam_fsdp_flow as flow
import train_sam_all_parts as original
import audit_sam_fsdp_merge as merge
from sam_parts_test_cache import atomic_json


def verify_source(path):
    source = original.read(path)
    if source['code_sha256'] != capacity.signature():
        raise ValueError('Capacity workflow code changed; use a separate output')
    for item in source['files'].values():
        if original.views.digest(item['path']) != item['sha256']:
            raise ValueError('Frozen capacity source changed: '+item['path'])
    legacy = original.read(source['legacy_plan'])
    bundle = engine.verify_plan(legacy)
    if source['warm_kind'] == 'flow':
        flow.completed_arm(Path(source['warm_dir']),Path(source['legacy_plan']))
    return source,bundle,legacy


def load_model(path, device):
    source,bundle,legacy = verify_source(path)
    root = Path(legacy['source_run'])/'joint17'
    model = merge.load_model(bundle,root,original.read(root/'summary.json'),original.read(root/'config.json'),torch.device('cpu'))
    warm = Path(source['warm_dir'])
    metadata = original.read(warm/'summary.json')
    saved = torch.load(warm/'model_best.pth',map_location='cpu',weights_only=False)
    if saved['config'] != original.read(warm/'config.json') or saved['epoch'] != metadata['best_epoch']:
        raise ValueError('Warm checkpoint metadata differs')
    model.load_state_dict(saved['model_state_dict'],strict=True)
    del saved
    adapted = capacity.CapacityModel.inherit(model)
    del model
    adapted = adapted.to(device).eval()
    return adapted,source,bundle


def train_only_sampling(metrics):
    patients = metrics['patients']
    expected = {f'train_{i:02d}' for i in range(1,55) if i != 28}
    if len(patients) != 53 or {p['case'] for p in patients} != expected:
        raise ValueError('Sampling requires complete53training patients')
    hard = {}
    for label in (1,9):
        ranked = sorted(patients,key=lambda p:(next(r['volume_dice'] for r in p['classes'] if r['label']==label),p['case']))
        hard[str(label)] = [p['case'] for p in ranked[:int(np.ceil(53/4))]]
    return dict(hard_cases=hard,hard_weight=2.,decision_source='Current warm checkpoint native train only')


def execute(args):
    from monai.losses import DiceCELoss
    from train_fsdp_research import allocator_limit
    device = torch.device(args.device)
    if device.type != 'cuda' or not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise ValueError('Use the original CUDA/BF16 environment')
    allocator_limit(device)
    model,source,bundle = load_model(args.source,device)
    cache = Path(source['cache_dir'])
    args.output.mkdir(parents=True,exist_ok=True)
    if args.action == 'audit':
        model.requires_grad_(False)
        token = original.views.digest(args.source)
        validation = capacity.evaluate(model,bundle,cache,device,'val',args.output/'best_exports',token)
        expected = original.read(Path(source['warm_dir'])/'summary.json')['best_metrics']
        for key in ('fsdp_volume_dice','other_volume_dice','all17_volume_dice'):
            if abs(validation[key]-expected[key]) > 1e-4:
                raise ValueError('Identity-initialized model failed source-score reproduction: '+key)
        training = capacity.evaluate(model,bundle,cache,device,'train',args.output/'train_exports',token)
        result = dict(complete=True,checkpoint_sha256=source['warm_checkpoint_sha256'],train=training,val=validation,
                      train_minus_val_volume_dice=training['fsdp_volume_dice']-validation['fsdp_volume_dice'],test_images_read=False)
        atomic_json(args.output/'summary.json',result)
        return result
    plan = original.read(args.plan)
    if (plan['source_sha256'] != original.views.digest(args.source)
            or plan['code_sha256'] != capacity.signature()
            or plan['source_fit_sha256'] != original.views.digest(Path(plan['audit_dir'])/'summary.json')):
        raise ValueError('Capacity training plan changed')
    start = args.start_dir
    initial = original.read(Path(plan['audit_dir'])/'summary.json')['val']
    initial_sha = source['warm_checkpoint_sha256']
    if start is not None:
        previous = flow.completed_arm(start,args.plan)
        saved = torch.load(start/'model_best.pth',map_location='cpu',weights_only=False)
        if saved['config'] != original.read(start/'config.json') or saved['epoch'] != previous['best_epoch']:
            raise ValueError('Capacity candidate checkpoint metadata differs')
        model.load_state_dict(saved['model_state_dict'],strict=True)
        del saved
        initial,initial_sha = previous['best_metrics'],previous['checkpoint_sha256']
    capacity.stage(model,args.mode)
    if args.action == 'score':
        model.requires_grad_(False)
        token = initial_sha
        validation = capacity.evaluate(model,bundle,cache,device,'val',args.output/'best_exports',token)
        for key in ('fsdp_volume_dice','other_volume_dice','all17_volume_dice'):
            if abs(validation[key]-initial[key]) > 1e-4:
                raise ValueError('Selected checkpoint validation failed reproduction: '+key)
        training = capacity.evaluate(model,bundle,cache,device,'train',args.output/'train_exports',token)
        result = dict(complete=True,checkpoint_sha256=initial_sha,mode=args.mode,train=training,val=validation,
                      train_minus_val_volume_dice=training['fsdp_volume_dice']-validation['fsdp_volume_dice'],test_images_read=False)
        atomic_json(args.output/'summary.json',result)
        return result
    config = dict(name=args.name,recipe='hard_sampling',capacity_mode=args.mode,epochs=args.epochs,patience=9,
        eval_every=3,auxiliary_weight=.25,plan_sha256=original.views.digest(args.plan),
        initial_checkpoint_sha256=initial_sha,code_sha256=capacity.signature(),seed=2026,threshold_fixed=.5,
        trainability={name:p.numel() for name,p in model.named_parameters() if p.requires_grad},
        sam_lr=1e-6 if start else 2e-6,head_lr=1e-5 if start else 2e-5,gate_lr=5e-4 if start else 1e-3,
        precision='CUDA BF16',protocol='53train/10val; native final17map; GTROI+5points; no test',
        optimizer='Fresh AdamW per stage; accumulation4; clip1; identical group LRs across depth probes; exact epoch resume')
    optimizer = capacity.LayerAdamW(model,args.output/'layer_updates.jsonl',config['sam_lr'],config['head_lr'],config['gate_lr'])
    def stage(current,epoch,warmup):
        capacity.stage(current,args.mode)
        optimizer.epoch,optimizer.update = epoch-30,0
    def validate(current,export=None):
        return capacity.evaluate(current,bundle,cache,device,'val',export)
    return engine.fit(args.output,model,optimizer,config,initial,bundle['entries']['train'],cache,
        plan['sampling'],device,capacity.runner,stage,validate,lambda:DiceCELoss(sigmoid=True,squared_pred=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('audit','train','score'))
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--plan',type=Path)
    parser.add_argument('--start-dir',type=Path)
    parser.add_argument('--name',default='capacity')
    parser.add_argument('--mode',choices=capacity.MODES,default='last2')
    parser.add_argument('--epochs',type=int,default=18)
    parser.add_argument('--device',default='cuda:0')
    args = parser.parse_args()
    if args.epochs < 1 or (args.action != 'audit' and args.plan is None):
        parser.error('Positive epoch budget and a training plan are required')
    for key in ('source','output','plan','start_dir'):
        if getattr(args,key) is not None:
            setattr(args,key,getattr(args,key).expanduser().resolve())
    if not args.output.is_relative_to(args.source.parent) or args.output == args.source.parent:
        raise ValueError('Capacity stage outputs must be within its new workflow directory')
    torch.set_num_threads(2)
    original.physical.sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(2)
    args.output.mkdir(parents=True,exist_ok=True)
    with (args.output/'stage.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            result = execute(args)
            print(json.dumps({key:value for key,value in result.items() if key not in ('train','val','best_metrics','initial_metrics')},indent=2),flush=True)
        except Exception as error:
            atomic_json(args.output/'failure.json',dict(complete=False,error=str(error),error_class=type(error).__name__,test_images_read=False))
            raise


if __name__ == '__main__':
    main()
