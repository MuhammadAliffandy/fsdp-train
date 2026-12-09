import contextlib
import copy
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import sam_fsdp_capacity as cap
import run_sam_fsdp_capacity as parent
import train_sam_fsdp_capacity as worker
import fsdp_research_model
import fsdp_research_metrics


def fake_model():
    sam = torch.nn.Module()
    sam.image_encoder = torch.nn.Module()
    sam.image_encoder.blocks = torch.nn.ModuleList([torch.nn.Linear(1,1) for _ in range(12)])
    sam.image_encoder.stem = torch.nn.Linear(1,1)
    sam.prompt_encoder = torch.nn.Linear(1,1)
    sam.prompt_encoder.embed_dim = 4
    sam.mask_decoder = torch.nn.Linear(1,1)
    original = fsdp_research_model.ResearchModel(sam)
    original.variant = 'history'
    return original


class CapacityTests(unittest.TestCase):
    def test_inheritance_is_exact_and_gate_only_changes_requested_fsdp_side(self):
        original = fake_model()
        model = cap.CapacityModel.inherit(original)
        for name,value in original.state_dict().items():
            torch.testing.assert_close(value,model.state_dict()[name],rtol=0,atol=0)
        logits,coarse,baseline = torch.ones(2),torch.ones(2),torch.full((2,),2.)
        with patch.object(fsdp_research_model.ResearchModel,'decode',return_value=(logits,coarse,baseline)):
            for label in (None,1,9,2):
                model.active_label=label
                torch.testing.assert_close(model.decode(None)[0],logits,rtol=0,atol=0)
            model.active_label=1
            model.decode(None)[0].sum().backward()
            self.assertGreater(float(model.fsdp_prior.grad[0]),0)
            self.assertEqual(float(model.fsdp_prior.grad[1]),0)
            with torch.no_grad(): model.fsdp_prior[0]=-.5
            self.assertTrue((model.decode(None)[0]<logits).all())
            for label in (9,2):
                model.active_label=label
                torch.testing.assert_close(model.decode(None)[0],logits,rtol=0,atol=0)

    def test_all_modes_activate_the_intended_blocks_and_cnn_but_not_prompt_encoder(self):
        for mode,(depth,gate) in cap.MODES.items():
            with self.subTest(mode=mode):
                model=cap.CapacityModel.inherit(fake_model())
                model.requires_grad_(False)
                cap.stage(model,mode)
                for i,block in enumerate(model.sam.image_encoder.blocks):
                    self.assertEqual(all(p.requires_grad for p in block.parameters()),i>=12-depth)
                self.assertEqual(all(p.requires_grad for p in model.sam.image_encoder.stem.parameters()),depth==12)
                self.assertFalse(any(p.requires_grad for p in model.sam.prompt_encoder.parameters()))
                self.assertTrue(all(p.requires_grad for p in model.full.parameters()))
                self.assertTrue(all(p.requires_grad for p in model.sam.mask_decoder.parameters()))
                self.assertEqual(model.fsdp_prior.requires_grad,gate)

    def test_layer_monitor_preserves_adamw_updates_and_optimizer_restore(self):
        with tempfile.TemporaryDirectory() as folder:
            model=torch.nn.Linear(2,1)
            reference=copy.deepcopy(model)
            optimizer=cap.LayerAdamW(model,Path(folder)/'layers.jsonl')
            plain=torch.optim.AdamW(reference.parameters(),lr=1e-5,weight_decay=1e-4)
            x=torch.tensor([[1.,2.]])
            for _ in range(2):
                for current,opt in ((model,optimizer),(reference,plain)):
                    opt.zero_grad()
                    (current(x)-1).square().sum().backward()
                    torch.nn.utils.clip_grad_norm_(current.parameters(),1.)
                    opt.step()
            for a,b in zip(model.parameters(),reference.parameters()):
                torch.testing.assert_close(a,b,rtol=0,atol=0)
            restored=copy.deepcopy(model)
            resumed=cap.LayerAdamW(restored,Path(folder)/'resume.jsonl')
            stream=io.BytesIO()
            torch.save(optimizer.state_dict(),stream)
            stream.seek(0)
            resumed.load_state_dict(torch.load(stream,weights_only=False))
            for current,opt in ((model,optimizer),(restored,resumed)):
                opt.zero_grad(); (current(x)-1).square().sum().backward(); opt.step()
            for a,b in zip(model.parameters(),restored.parameters()):
                torch.testing.assert_close(a,b,rtol=0,atol=0)
            record=json.loads((Path(folder)/'layers.jsonl').read_text().splitlines()[0])
            group=record['groups'][0]
            self.assertGreater(group['sampled_weight_update_norm'],0)
            self.assertLessEqual(group['gradient_norm_after_clipping'],1.000001)

    def fixture(self,root):
        rows=[]; entries=dict(train=[],val=[])
        native=dict(size=[4]*3,spacing=[.5,.5,1.],origin=[0.]*3,direction=np.eye(3).ravel().tolist())
        for split,indices in (('train',[i for i in range(1,55) if i!=28]),('val',range(1,11))):
            for i in indices:
                alias=f'{split}_{i:02d}'
                truth=np.zeros((4,4,4),np.uint8); truth.ravel()[:3]=[1,9,2]
                path=root/f'{alias}.pt'
                torch.save(dict(case=alias,native_target=truth,native=native),path)
                rows.append(dict(case=alias,split=split,path=str(path),sha256=cap.original.views.digest(path),counts={'1':1,'9':1,'2':1}))
                for label in (1,2,9):
                    sample=root/f'{alias}_{label}.pt'
                    torch.save(dict(case=alias,class_id=label,native=native),sample)
                    entries[split].append(dict(case=alias,label=label,file=sample.name,sha256=cap.original.views.digest(sample),target_retention=1.))
        return dict(rows=rows,entries=entries,mapping={str(i):f'class{i}' for i in range(18)})

    def test_native_evaluator_matches_original_and_resumes_both_splits_without_inference(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder); bundle=self.fixture(root)
            model=torch.nn.Linear(1,1)
            calls=[]
            def inference(current,sample,device,seed,*args,**kwargs):
                self.assertTrue(torch.is_inference_mode_enabled())
                calls.append((sample['case'],sample['class_id'],seed))
                logits=torch.full((1,1,4,4,4),-2.)
                location={1:0,9:1,2:2}[sample['class_id']]
                logits.flatten()[location]=2.
                return None,{5:dict(refined=logits)}
            surface=lambda *a:dict(surface_dice_1mm=1.,surface_dice_0_5mm=1.,hd95_mm=0.,empty_prediction=False)
            with patch.object(cap,'run_sample',side_effect=inference), \
                 patch.object(fsdp_research_model,'run_sample',side_effect=inference), \
                 patch.object(fsdp_research_metrics,'surface_metrics',side_effect=surface), \
                 patch.object(cap.original.physical,'restore_logits',side_effect=lambda value,sample:value), \
                 contextlib.redirect_stdout(io.StringIO()):
                actual=cap.evaluate(model,bundle,root,torch.device('cpu'),'val',root/'val_exports','fixed',surface)
                baseline=cap.original.validate(model,bundle,root,torch.device('cpu'))
                self.assertEqual(actual,baseline)
                training=cap.evaluate(model,bundle,root,torch.device('cpu'),'train',root/'train_exports','fixed',surface)
            self.assertEqual(training['fsdp_volume_dice'],1.)
            self.assertIn(('val_01',1,2127),calls)
            self.assertIn(('val_01',9,2135),calls)
            with patch.object(cap,'run_sample',side_effect=AssertionError('cached cases reinferred')),contextlib.redirect_stdout(io.StringIO()):
                for split,reference in (('val',actual),('train',training)):
                    self.assertEqual(cap.evaluate(model,bundle,root,torch.device('cpu'),split,root/f'{split}_exports','fixed',surface),reference)
            (root/'val_exports/val_01_prediction17.nii.gz').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'identity changed'):
                cap.evaluate(model,bundle,root,torch.device('cpu'),'val',root/'val_exports','fixed',surface)

    def test_capacity_flow_uses_same_source_and_only_continues_eligible_mode(self):
        for failure in (False,True):
            with self.subTest(failure=failure),tempfile.TemporaryDirectory() as folder:
                root=Path(folder).resolve(); warm=root/'warm'; warm.mkdir(); (warm/'model_best.pth').write_bytes(b'warm')
                args=SimpleNamespace(source_flow=root/'old_flow',output=root/'capacity',probe_epochs=18,continuation_epochs=24)
                source=dict(warm_dir=str(warm),warm_checkpoint_sha256='warm',minimum_gain=.001,maximum_other_drop=.02)
                patients=[dict(case=f'train_{i:02d}',classes=[dict(label=k,volume_dice=i/100) for k in (1,9)]) for i in range(1,55) if i!=28]
                metrics=dict(fsdp_volume_dice=.46,other_volume_dice=.85,all17_volume_dice=.8)
                audit=dict(complete=True,test_images_read=False,checkpoint_sha256='warm',val=metrics,train={**metrics,'patients':patients})
                scores=dict(last2=.462,last4=.49,prior_gate=.51,full_encoder=.52,continuation=.515)
                stages=[]; commands=[]
                def child(command,output,stage,env):
                    stages.append(stage); commands.append(command)
                    if failure and stage=='capacity_last4': raise RuntimeError('stage stopped')
                    target=Path(command[command.index('--output')+1]); target.mkdir(parents=True,exist_ok=True)
                    if stage=='source_best_train_val': cap.atomic_json(target/'summary.json',audit)
                    elif stage=='selected_best_train_val':
                        cap.atomic_json(target/'summary.json',{**audit,'checkpoint_sha256':'continuation','train':{**audit['train'],'fsdp_volume_dice':.65}})
                    else:
                        name=stage.removeprefix('capacity_'); mode=command[command.index('--mode')+1]
                        result=dict(complete=True,best_metrics={**metrics,'fsdp_volume_dice':scores[name],
                            'other_volume_dice':.80 if name=='full_encoder' else .85},checkpoint_sha256=name,optimizer_updates=1)
                        cap.atomic_json(target/'summary.json',result)
                        cap.atomic_json(target/'config.json',dict(capacity_mode=mode,epochs=int(command[command.index('--epochs')+1])))
                        cap.atomic_json(target/'history.json',[dict(validation=result['best_metrics'])])
                with patch.object(parent,'prepare_source',return_value=source), \
                     patch.object(worker,'verify_source',return_value=(source,{},{})), \
                     patch.object(parent.previous,'child',side_effect=child), \
                     patch.object(parent.previous,'completed_arm',side_effect=lambda p,*a:cap.original.read(p/'summary.json')), \
                     patch.object(parent,'write_report'), \
                     patch.object(parent.subprocess,'run',return_value=SimpleNamespace(returncode=0,stdout='GPU-unit',stderr='')), \
                     patch.object(parent.shutil,'disk_usage',return_value=SimpleNamespace(free=100*2**30)), \
                     contextlib.redirect_stdout(io.StringIO()):
                    if failure:
                        with self.assertRaisesRegex(RuntimeError,'stage stopped'): parent.execute(args)
                        self.assertFalse((args.output/'summary.json').exists())
                    else:
                        parent.execute(args)
                        result=cap.original.read(args.output/'summary.json')
                        self.assertEqual(result['selected_arm'],'continuation')
                        self.assertEqual(result['source_train_dice'],.46)
                        self.assertEqual(result['selected_train_dice'],.65)
                        self.assertFalse(result['test_images_read'])
                        continuation=next(c for c in commands if 'continuation' in c)
                        self.assertEqual(continuation[continuation.index('--mode')+1],'prior_gate')
                self.assertEqual(stages[:3],['source_best_train_val','capacity_last2','capacity_last4'])
                if failure: self.assertEqual(len(stages),3)

    def test_capacity_launcher_forwards_source_budgets_and_gpu_environment(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder); (root/'scripts').mkdir(); (root/'bin').mkdir()
            source=Path(__file__).resolve().parents[1]/'scripts/launch_sam_fsdp_capacity.sh'
            shutil.copy(source,root/'scripts'/source.name)
            wrapper=root/'bin/python'
            wrapper.write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$@" > "$CAP_ARGS"\nprintf "%s %s\\n" "$GPU_ID" "$ALLOW_GPU_SHARING" > "$CAP_ENV"\n')
            wrapper.chmod(0o755)
            result=subprocess.run(['bash',str(root/'scripts'/source.name)],capture_output=True,text=True,timeout=10,
                env={**os.environ,'CONDA_DEFAULT_ENV':'fsdp-med3d','SAM_CAPACITY_SOURCE_FLOW':str(root/'best flow'),
                     'SAM_CAPACITY_PROBE_EPOCHS':'6','SAM_CAPACITY_CONTINUATION_EPOCHS':'0','GPU_ID':'0',
                     'ALLOW_GPU_SHARING':'1','CAP_ARGS':str(root/'args'),'CAP_ENV':str(root/'env'),
                     'PATH':str(root/'bin')+os.pathsep+os.environ['PATH']})
            self.assertEqual(result.returncode,0,result.stderr)
            values=(root/'args').read_text().splitlines()
            self.assertIn('scripts/run_sam_fsdp_capacity.py',values)
            self.assertEqual(values[values.index('--source-flow')+1],str(root/'best flow'))
            self.assertEqual(values[values.index('--probe-epochs')+1],'6')
            self.assertEqual(values[values.index('--continuation-epochs')+1],'0')
            self.assertEqual((root/'env').read_text().strip(),'0 1')


if __name__=='__main__': unittest.main()
