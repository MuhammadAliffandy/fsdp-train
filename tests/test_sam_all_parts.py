import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import train_sam_all_parts as experiment


class AllPartsTests(unittest.TestCase):
    def test_cohort_rejects_test_patients_and_bad_training_case(self):
        rows = [dict(split='train', case=f'train_{i:02d}') for i in range(1, 55) if i != 28]
        rows += [dict(split='val', case=f'val_{i:02d}') for i in range(1, 11)]
        experiment.check_cohort(rows)
        for replacement in (dict(split='test', case='test_01'), dict(split='train', case='train_28'), rows[1]):
            with self.subTest(replacement=replacement), self.assertRaises(ValueError):
                experiment.check_cohort([replacement, *rows[1:]])

    def test_balanced_sampling_preserves_auxiliary_views_and_matches_step_budget(self):
        entries = [dict(label=k, case=f'train_{i:02d}') for k in (1, 9) for i in range(1, 5)]
        entries += [dict(label=k, case=f'train_{i:02d}') for k in range(2, 9) for i in range(1, 5)]
        joint = experiment.epoch_samples(entries, 'joint17', 42)
        control = experiment.epoch_samples(entries, 'fsdp_only', 42)
        self.assertEqual(joint, experiment.epoch_samples(entries, 'joint17', 42))
        self.assertEqual(len(joint), len(control))
        self.assertEqual(sum(entries[i]['label'] in (1, 9) for i in joint), len(joint) // 2)
        self.assertTrue(all(entries[i]['label'] in (1, 9) for i in control))
        self.assertEqual({i for i in joint if entries[i]['label'] not in (1, 9)}, set(range(8, len(entries))))
        self.assertTrue(set(range(8)) <= set(joint))
        self.assertEqual(sum(entries[i]['label'] == 1 for i in joint), sum(entries[i]['label'] == 9 for i in joint))

    def test_other_structure_success_does_not_mask_fsdp_failure(self):
        truth = np.zeros((8, 8, 8), np.uint8)
        truth[0, 0, 0], truth[1, 0, 0] = 1, 9
        truth[2:7] = 2
        prediction = np.where(truth == 2, 2, 0)
        case = dict(case='val_01', native_target=truth, native=dict(spacing=[.5] * 3))
        result = experiment.score_case(case, prediction, {str(i): str(i) for i in range(1, 18)},
                                       lambda *a: dict(surface_dice_1mm=0.))
        self.assertEqual(result['fsdp']['volume_dice'], 0.)
        self.assertEqual(result['fsdp']['fn'], 2)
        self.assertEqual(result['other_volume_dice'], 1.)

    def test_warm_start_loads_exact_weights_and_rejects_changed_metadata(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'model_best.pth'
            source = torch.nn.Linear(3, 2)
            config = dict(labels=list(range(2, 9)), frozen='fixture')
            torch.save(dict(model_state_dict=source.state_dict(), epoch=20, config=config), path)
            bundle = dict(identity=dict(source_checkpoint_sha256=experiment.views.digest(path)),
                          source_config=config, source_best_epoch=20)
            target = torch.nn.Linear(3, 2)
            experiment.load_warm_start(target, path, bundle)
            for k, value in target.state_dict().items():
                torch.testing.assert_close(value, source.state_dict()[k], rtol=0, atol=0)
            bundle['source_best_epoch'] = 19
            with self.assertRaisesRegex(ValueError, 'metadata differs'):
                experiment.load_warm_start(target, path, bundle)
            path.write_bytes(b'changed weights')
            with self.assertRaisesRegex(ValueError, 'checkpoint changed'):
                experiment.load_warm_start(target, path, bundle)

    def test_cpu_preparation_fits_fsdp_grids_from_train_only_and_keeps_source_unchanged(self):
        import evaluate_sam_parts_test as evaluator
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / 'source'
            source.mkdir()
            (source / 'config.json').write_text('{}')
            audit = root / 'audit.json'
            audit.write_text('{}')
            native_root = root / 'native'
            native_root.mkdir()
            rows, coverage = [], dict(train=[], val=[])
            for split, indices in (('train', [i for i in range(1, 55) if i != 28]), ('val', list(range(1, 11)))):
                for index in indices:
                    alias = f'{split}_{index:02d}'
                    target = np.zeros((4, 4, 4), np.uint8)
                    target.ravel()[:3] = [1, 9, 2]
                    target[3, 3, 3] = 1
                    case = dict(case=alias, raw_native=np.arange(64).reshape(4, 4, 4).astype(np.float32) - 1000,
                        native_target=target, native=dict(size=[4] * 3, spacing=[.5 if split == 'train' else 1000.] * 3,
                        origin=[0.] * 3, direction=np.eye(3).ravel().tolist()))
                    path = native_root / f'{alias}.pt'
                    torch.save(case, path)
                    rows.append(dict(split=split, case=alias, path=str(path), sha256=experiment.views.digest(path)))
                    coverage[split].extend(dict(case=alias, label=k, target_voxels=int((target == k).sum())) for k in range(1, 18))
            catalog = root / 'original/preprocessing/prepared.json'
            catalog.parent.mkdir(parents=True)
            catalog.write_text(__import__('json').dumps(dict(coverage=coverage)))
            norm = dict(clip_lower=-2000., clip_upper=2000., mean=-500., std=500.)
            original_plans = {str(k): dict(shape=[96, 160, 208], spacing=[.5] * 3) for k in experiment.views.LABELS}
            proof = dict(rows=rows, prepared_path=str(catalog), prepared_sha256=experiment.views.digest(catalog),
                         manifest_sha256='fixture', normalization=norm, plans=original_plans)
            args = SimpleNamespace(source_run=source, source_audit=audit, manifest=root / 'manifest.json', cache_dir=root / 'cache')
            def sample(case, label, plan, normalization):
                mask = case['native_target'] == label
                return dict(case=case['case'], name=f'{case["case"]}_C{label:02d}', native_target=mask,
                    image=torch.zeros((1, 1, 4, 4, 4)), metadata=dict(target_retention=1.), roundtrip_dice=1.)
            config = dict(mapping={str(k): str(k) for k in range(18)})
            summary = dict(checkpoint_sha256='fixture', best_epoch=20)
            with patch.object(evaluator, 'frozen_inputs', return_value=(config, summary, proof, dict(parameters={}), [])), \
                 patch.object(experiment.views, 'make_view', side_effect=sample), \
                 patch.object(experiment.grid_fitting, 'fit', side_effect=lambda rows, plans, report:
                              {str(k): plans[str(k)] for k in experiment.FSDP}), \
                 patch.object(torch.cuda, '_lazy_init', side_effect=AssertionError('CPU preparation used CUDA')):
                experiment.prepare(args)
            prepared = experiment.read(args.cache_dir / 'prepared.json')
            self.assertEqual(prepared['plans']['1']['spacing'], [.25] * 3)
            self.assertEqual(prepared['plans']['9']['spacing'], [.25] * 3)
            self.assertEqual(prepared['plans']['2'], original_plans['2'])
            self.assertEqual(prepared['normalization'], norm)
            self.assertEqual(len(prepared['entries']['train']), 53 * 3)
            self.assertEqual(len(prepared['entries']['val']), 10 * 3)
            self.assertFalse(prepared['test_images_read'])
            for row in rows:
                self.assertEqual(experiment.views.digest(row['path']), row['sha256'])

    def test_preparation_failure_prevents_gpu_and_training_start(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'scripts').mkdir()
            (root / 'bin').mkdir()
            launcher = Path(__file__).resolve().parents[1] / 'scripts/launch_sam_all_parts_nohup.sh'
            shutil.copy(launcher, root / 'scripts' / launcher.name)
            python = root / 'bin/python'
            python.write_text('#!/usr/bin/env bash\nif [[ "$*" == *" prepare "* ]]; then exit 3; fi\ntouch unexpected_gpu_or_training\n')
            python.chmod(0o755)
            result = subprocess.run(['bash', str(root / 'scripts' / launcher.name)],
                env={**os.environ, 'CONDA_DEFAULT_ENV': 'fsdp-med3d', 'PATH': str(root / 'bin') + os.pathsep + os.environ['PATH']},
                capture_output=True, text=True, timeout=10)
            self.assertEqual(result.returncode, 3, result.stderr)
            self.assertFalse((root / 'unexpected_gpu_or_training').exists())
            self.assertFalse((root / 'logs/sam_all_parts/latest.pid').exists())


if __name__ == '__main__':
    unittest.main()
