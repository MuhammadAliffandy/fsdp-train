import contextlib
import copy
import io
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import sam_fsdp_flow_policy as policy
import train_sam_fsdp_flow as trainer
import run_sam_fsdp_flow as flow


class FlowTests(unittest.TestCase):
    def entries(self, auxiliary=4):
        return [dict(case=f'train_{case:02d}', label=label) for case in range(1, 55) if case != 28
                for label in (1, 9, *range(2, 2 + auxiliary))]

    def sampling(self):
        return dict(hard_cases={str(label): [f'train_{i:02d}' for i in range(1, 15)] for label in (1, 9)},
                    hard_weight=2., positive_bce_weight=1., negative_bce_weight=1.5)

    def test_sampler_matches_dose_covers_every_case_and_upsamples_hard_train_views(self):
        entries, sampling = self.entries(), self.sampling()
        baseline = policy.order(entries, sampling, False, 2027)
        hard = policy.order(entries, sampling, True, 2027)
        self.assertEqual(hard, policy.order(entries, sampling, True, 2027))
        for indices in (baseline, hard):
            self.assertEqual(len(indices), 424)
            self.assertEqual(set(indices), set(range(len(entries))))
            self.assertEqual(sum(entries[i]['label'] in (1, 9) for i in indices), 212)
            self.assertEqual(sum(entries[i]['label'] == 1 for i in indices), 106)
        counts = dict(hard=0, other=0)
        for seed in range(100):
            for index in policy.order(entries, sampling, True, seed):
                entry = entries[index]
                if entry['label'] in (1, 9):
                    key = 'hard' if entry['case'] in sampling['hard_cases'][str(entry['label'])] else 'other'
                    counts[key] += 1
        self.assertGreater(counts['hard'] / 28, 1.25 * counts['other'] / 78)
        with self.assertRaisesRegex(ValueError, 'non-training'):
            policy.order([*entries, dict(case='val_01', label=1)], sampling, True, 2026)

    def test_plan_uses_only_training_side_scores_and_confusion_counts(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'joint17').mkdir()
            rows = [dict(split='train', case=f'train_{i:02d}') for i in range(1, 55) if i != 28]
            rows += [dict(split='val', case=f'val_{i:02d}') for i in range(1, 11)]
            trainer.atomic_json(root / 'summary.json', dict(complete=True, optimizer_updates=0, test_images_read=False,
                results=dict(joint17=dict(train=dict(patients=53, expected_patients=53, complete=True),
                                         val=dict(volume_dice=0.)))))
            trainer.atomic_json(root / 'contract.json', dict(checkpoints=dict(joint17='source')))
            for i, row in enumerate(r for r in rows if r['split'] == 'train'):
                trainer.atomic_json(root / 'joint17' / (row['case'] + '.json'), dict(case=row['case'], split='train',
                    checkpoint_sha256='source', sides={str(label): dict(volume_dice=i/53, tp=10, fp=20, fn=5) for label in (1,9)}))
            plan = policy.make_plan(root, dict(rows=rows))
            self.assertEqual(plan['negative_bce_weight'], 1.5)
            self.assertEqual(plan['positive_bce_weight'], 1.)
            self.assertEqual(plan['hard_cases']['1'], [f'train_{i:02d}' for i in range(1,15)])
            summary = trainer.original.read(root / 'summary.json')
            summary['results']['joint17']['val']['volume_dice'] = 1.
            trainer.atomic_json(root / 'summary.json', summary)
            self.assertEqual(policy.make_plan(root, dict(rows=rows)), plan)

    def test_detail_loss_changes_fp_gradient_without_changing_context_or_padding(self):
        class Base(torch.nn.Module):
            def forward(self, logits, target):
                return F.binary_cross_entropy_with_logits(logits, target)
        class Dice(torch.nn.Module):
            def forward(self, logits, target):
                return logits.sum() * 0
        logits = torch.zeros(1,1,1,1,3, requires_grad=True)
        target = torch.tensor([0.,1.,0.]).reshape_as(logits)
        valid = torch.tensor([True,True,False]).reshape_as(logits)
        criterion = policy.DetailLoss(Base(), Dice(), 1., 1.5)
        loss = trainer.original.physical.masked_loss(criterion, logits, target, valid)
        loss.backward()
        np.testing.assert_allclose(logits.grad.ravel().numpy(), [.3,-.2,0.], atol=1e-7)
        context = trainer.original.physical.masked_loss(criterion, logits, target, valid)
        self.assertAlmostEqual(float(context.detach()), float(np.log(2)), places=6)

    def test_selection_rejects_other_structure_regression_and_keeps_source_without_gain(self):
        source = dict(fsdp_volume_dice=.44, other_volume_dice=.85)
        results = {name: dict(best_metrics=dict(fsdp_volume_dice=fsdp, other_volume_dice=other))
                   for name, fsdp, other in [('control',.45,.85), ('hard_sampling',.51,.84), ('error_loss',.8,.7)]}
        self.assertEqual(policy.select(results, source), 'hard_sampling')
        self.assertIsNone(policy.select({'control':dict(best_metrics=source)}, source))

    def test_training_reactivates_cnn_after_frozen_audit_loader(self):
        model = torch.nn.Module()
        model.sam = torch.nn.ModuleDict(dict(prompt=torch.nn.Linear(1,1), decoder=torch.nn.Linear(1,1)))
        model.refiner = torch.nn.Linear(1,1)
        model.requires_grad_(False)
        def stage(current, *unused):
            current.sam['prompt'].requires_grad_(False)
            current.sam['decoder'].requires_grad_(True)
        trainer.enable_training(model, stage)
        self.assertTrue(all(p.requires_grad for p in model.refiner.parameters()))
        self.assertTrue(all(p.requires_grad for p in model.sam['decoder'].parameters()))
        self.assertFalse(any(p.requires_grad for p in model.sam['prompt'].parameters()))

    def test_epoch_resume_matches_uninterrupted_real_optimizer_and_saved_best(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            cache = root / 'cache'
            cache.mkdir()
            entries = self.entries(auxiliary=2)
            for index, entry in enumerate(entries):
                path = cache / f'{index}.pt'
                torch.save(dict(case=entry['case'], class_id=entry['label'], value=torch.tensor([.5])), path)
                entry.update(file=path.name, sha256=policy.views.digest(path))
            config = dict(name='control', recipe='control', epochs=3, eval_every=3, patience=6, auxiliary_weight=.25)
            def fresh():
                torch.manual_seed(99); np.random.seed(99); random.seed(99)
                model = torch.nn.Linear(1,1,bias=False)
                with torch.no_grad(): model.weight.fill_(.2)
                return model, torch.optim.SGD(model.parameters(), lr=.01, momentum=.9)
            def metrics(model):
                score = 1 / (1 + (float(model.weight.detach()) - .7)**2)
                return dict(fsdp_volume_dice=score, other_volume_dice=.9, all17_volume_dice=(score+.9)/2)
            def validate(model, export=None):
                if export is not None:
                    export.mkdir(exist_ok=True)
                    for i in range(1,11):
                        (export / f'val_{i:02d}_prediction17.nii.gz').write_text(str(float(model.weight.detach())))
                return metrics(model)
            def runner(model, sample, device, seed, criterion, **kwargs):
                noise = torch.randn(1) * .01 + np.random.normal() * .001 + random.random() * .001
                return (model(sample['value'] + noise) - .35).square().mean(), None
            def fit(path, model, optimizer, execute):
                return trainer.fit(path, model, optimizer, config, metrics(model), entries, cache, self.sampling(),
                    torch.device('cpu'), execute, lambda m,*a: m.train(), validate, lambda: None)
            with contextlib.redirect_stdout(io.StringIO()), patch.object(trainer.shutil, 'disk_usage', return_value=SimpleNamespace(free=100*2**30)):
                full_model, full_optimizer = fresh()
                full = fit(root / 'full', full_model, full_optimizer, runner)
                model, optimizer = fresh()
                calls = 0
                def interrupted(*args, **kwargs):
                    nonlocal calls
                    calls += 1
                    if calls == 215:
                        raise RuntimeError('simulated interrupted epoch')
                    return runner(*args, **kwargs)
                with self.assertRaisesRegex(RuntimeError, 'interrupted epoch'):
                    fit(root / 'resumed', model, optimizer, interrupted)
                model, optimizer = fresh()
                resumed = fit(root / 'resumed', model, optimizer, runner)
            torch.testing.assert_close(model.weight, full_model.weight, rtol=0, atol=0)
            self.assertEqual(full['best_metrics'], resumed['best_metrics'])
            self.assertEqual(full['optimizer_updates'], resumed['optimizer_updates'])
            self.assertEqual(trainer.original.read(root / 'full/history.json'), trainer.original.read(root / 'resumed/history.json'))
            self.assertEqual(resumed['completed_epochs'], 3)
            (root/'resumed/best_exports/val_01_prediction17.nii.gz').write_text('changed export')
            with self.assertRaisesRegex(ValueError, 'Completed workflow arm changed'):
                fit(root/'resumed', model, optimizer, runner)

    def workflow(self, root):
        paths = {key: root / key for key in ('source_run','cache_dir','merge_dir','quality_dir','output')}
        for path in paths.values(): path.mkdir()
        (paths['source_run'] / 'joint17').mkdir()
        (paths['source_run'] / 'joint17/model_best.pth').write_bytes(b'source')
        trainer.atomic_json(paths['source_run'] / 'joint17/summary.json', dict(best_metrics=dict(fsdp_volume_dice=.43, other_volume_dice=.85)))
        return SimpleNamespace(**paths, source_audit=root/'audit', manifest=root/'manifest', probe_epochs=12, continuation_epochs=24)

    def test_full_stage_sequence_and_no_later_stage_after_failure(self):
        for fail in (False, True):
            with self.subTest(fail=fail), tempfile.TemporaryDirectory() as folder:
                args = self.workflow(Path(folder).resolve())
                plan = dict(arms=list(policy.ARMS), sampling=self.sampling(), patience=6,
                            minimum_gain=.001, maximum_other_drop=.02)
                stages, commands = [], []
                scores = dict(control=.44, hard_sampling=.5, context01=.46, error_loss=.47, continuation=.52)
                def child(command, root, stage, env):
                    stages.append(stage); commands.append(command)
                    if fail and stage == 'training_hard_sampling':
                        raise RuntimeError('child stopped')
                    if stage.startswith('training_'):
                        name = stage.removeprefix('training_')
                        path = args.output / 'arms' / name
                        path.mkdir(parents=True)
                        trainer.atomic_json(path/'summary.json', dict(complete=True, best_metrics=dict(
                            fsdp_volume_dice=scores[name], other_volume_dice=.85), checkpoint_sha256=name, optimizer_updates=1))
                with patch.object(flow, 'child', side_effect=child), patch.object(flow, 'build_plan', return_value=plan), \
                     patch.object(trainer, 'verify_plan', return_value={}), \
                     patch.object(flow, 'completed_arm', side_effect=lambda path,*a: trainer.original.read(path/'summary.json')), \
                     patch.object(flow, 'report_files') as report, \
                     patch.object(flow.subprocess, 'run', return_value=SimpleNamespace(returncode=0,stdout='GPU-unit',stderr='')), \
                     patch.object(flow.shutil, 'disk_usage', return_value=SimpleNamespace(free=100*2**30)), \
                     contextlib.redirect_stdout(io.StringIO()):
                    if fail:
                        with self.assertRaisesRegex(RuntimeError, 'child stopped'): flow.execute(args)
                        self.assertFalse((args.output/'summary.json').exists())
                        report.assert_not_called()
                    else:
                        flow.execute(args)
                        result = trainer.original.read(args.output/'summary.json')
                        self.assertEqual(result['selected_arm'], 'continuation')
                        self.assertFalse(result['test_images_read'])
                        self.assertFalse(result['target_achieved'])
                        continuation = commands[-1]
                        self.assertEqual(continuation[continuation.index('--recipe')+1], 'hard_sampling')
                self.assertEqual(stages[:4], ['quality_validation_cpu','quality_train_inference','training_control','training_hard_sampling'])
                if fail: self.assertEqual(len(stages), 4)
                else: self.assertEqual(stages[-3:], ['training_context01','training_error_loss','training_continuation'])

    def test_child_failure_is_recorded_and_raises(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(RuntimeError, 'returncode=17'):
                flow.child([sys.executable,'-c','raise SystemExit(17)'],Path(folder),'unit_failure',os.environ.copy())
            self.assertEqual(trainer.original.read(Path(folder)/'active_child.json')['returncode'], 17)

    def test_one_command_launcher_forwards_budgets_and_gpu_environment(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root/'scripts').mkdir()
            (root/'bin').mkdir()
            source = Path(__file__).resolve().parents[1]/'scripts/launch_sam_fsdp_flow.sh'
            shutil.copy(source, root/'scripts'/source.name)
            wrapper = root/'bin/python'
            wrapper.write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$@" > "$FLOW_CAPTURE"\nprintf "%s %s\\n" "$GPU_ID" "$ALLOW_GPU_SHARING" > "$FLOW_ENV_CAPTURE"\n')
            wrapper.chmod(0o755)
            result = subprocess.run(['bash',str(root/'scripts'/source.name)], capture_output=True, text=True, timeout=10,
                env={**os.environ,'CONDA_DEFAULT_ENV':'fsdp-med3d', 'SAM_MERGE_AUDIT_DIR':str(root/'merge'),
                     'SAM_FLOW_OUTPUT_DIR':str(root/'flow output'), 'SAM_FLOW_PROBE_EPOCHS':'5',
                     'SAM_FLOW_CONTINUATION_EPOCHS':'0','GPU_ID':'0','ALLOW_GPU_SHARING':'1',
                     'FLOW_CAPTURE':str(root/'args'),'FLOW_ENV_CAPTURE':str(root/'env'),
                     'PATH':str(root/'bin')+os.pathsep+os.environ['PATH']})
            self.assertEqual(result.returncode,0,result.stderr)
            values = (root/'args').read_text().splitlines()
            self.assertIn('scripts/run_sam_fsdp_flow.py',values)
            self.assertEqual(values[values.index('--probe-epochs')+1],'5')
            self.assertEqual(values[values.index('--continuation-epochs')+1],'0')
            self.assertEqual(values[values.index('--output')+1],str(root/'flow output'))
            self.assertEqual((root/'env').read_text().strip(),'0 1')


if __name__ == '__main__':
    unittest.main()
