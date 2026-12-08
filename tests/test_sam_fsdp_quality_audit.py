import contextlib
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import audit_sam_fsdp_quality as audit
import evaluate_sam_parts_test


class QualityAuditTests(unittest.TestCase):
    def case(self, alias='val_01'):
        truth = np.zeros((8, 9, 10), np.uint8)
        truth[2:4, 3:5, 4:6] = 1
        truth[5:7, 3:5, 4:6] = 9
        native = dict(size=list(truth.shape), spacing=[.5, .5, 2.], origin=[-3., 4., 5.],
                      direction=np.eye(3).ravel().tolist())
        return dict(case=alias, native_target=truth, native=native,
                    raw_native=np.arange(truth.size, dtype=np.float32).reshape(truth.shape) - 500)

    def test_counts_volume_units_wrong_side_and_empty_prediction(self):
        case = self.case()
        prediction = case['native_target'].copy()
        prediction[prediction == 9] = 1
        prediction[0, 0, :4] = 9
        result = audit.measure(case, prediction)
        self.assertEqual((result['tp'], result['fp'], result['fn']), (16, 4, 0))
        self.assertEqual(result['precision'], .8)
        self.assertEqual(result['recall'], 1.)
        self.assertEqual(result['predicted_to_gt_volume_ratio'], 1.25)
        self.assertEqual(result['gt_volume_mm3'], 8.)
        self.assertEqual(result['predicted_volume_mm3'], 10.)
        self.assertEqual(result['sides']['9']['volume_dice'], 0.)
        empty = audit.measure(case, np.zeros_like(prediction))
        self.assertEqual((empty['volume_dice'], empty['precision'], empty['recall']), (0., 0., 0.))
        summary = audit.aggregate([result, empty])
        self.assertEqual(summary['empty_predictions'], 1)
        self.assertAlmostEqual(summary['volume_dice'], 4 / 9)
        self.assertAlmostEqual(summary['micro_volume_dice'], 32 / 52)

    def fixture(self, root):
        root = root.resolve()
        cache, run, merged, warm = [root / p for p in ('cache', 'run', 'merge', 'warm')]
        for folder in (cache, run, merged, warm):
            folder.mkdir()
        source_audit = root / 'source_audit.json'
        source_audit.write_text('{}')
        identity = dict(source_checkpoint_sha256='warm', source_audit_sha256=audit.views.digest(source_audit),
                        code_sha256=audit.views.digest(Path(audit.experiment.__file__)),
                        grid_code_sha256=audit.views.digest(Path(audit.experiment.grid_fitting.__file__)))
        rows = []
        for split, indexes in (('train', [i for i in range(1, 55) if i != 28]), ('val', range(1, 11))):
            for index in indexes:
                alias = f'{split}_{index:02d}'
                path = cache / f'{alias}.pt'
                torch.save(self.case(alias), path)
                rows.append(dict(case=alias, split=split, path=str(path), sha256=audit.views.digest(path)))
        bundle = dict(complete=True, test_images_read=False, labels=list(range(1, 18)),
                      rows=rows, identity=identity, normalization={}, source_run=str(warm), entries=dict(train=[]))
        audit.atomic_json(cache / 'prepared.json', bundle)
        merge_summary = dict(complete=True, test_images_read=False, patients_per_arm=10,
                             source_run=str(run), cache_sha256=audit.views.digest(cache / 'prepared.json'), results={})
        for arm in audit.ARMS:
            (run / arm).mkdir()
            (merged / arm).mkdir()
            checkpoint = run / arm / 'model_best.pth'
            checkpoint.write_bytes(arm.encode())
            sha = audit.views.digest(checkpoint)
            audit.atomic_json(run / arm / 'summary.json', dict(complete=True, test_images_read=False,
                              checkpoint_sha256=sha, best_epoch=1))
            audit.atomic_json(run / arm / 'config.json', dict(test_images_read=False, arm=arm,
                              source=identity, cache_sha256=merge_summary['cache_sha256']))
            patients = []
            for row in (r for r in rows if r['split'] == 'val'):
                case = self.case(row['case'])
                mask = merged / arm / f'{row["case"]}_fsdp_before.nii.gz'
                audit.physical.sitk.WriteImage(audit.physical.image_xyz(case['native_target'], case['native']), str(mask), True)
                record = dict(case=row['case'], before=audit.measure(case, case['native_target']),
                              artifact_sha256=dict(fsdp_before=audit.views.digest(mask)))
                patients.append(record)
                audit.atomic_json(merged / arm / f'{row["case"]}.json', record)
            merge_summary['results'][arm] = dict(checkpoint_sha256=sha, patients=patients)
        audit.atomic_json(merged / 'summary.json', merge_summary)
        args = SimpleNamespace(cache_dir=cache, run_dir=run, merge_dir=merged, output=root / 'quality',
            source_audit=source_audit, manifest=root / 'manifest.json', resume=True, phase='validation', device='cuda:0')
        frozen = (None, dict(checkpoint_sha256='warm'), dict(normalization={}), None, [])
        return args, frozen, bundle

    def test_cpu_report_then_interrupted_train_resume_produces_full_cohort(self):
        with tempfile.TemporaryDirectory() as folder:
            args, frozen, bundle = self.fixture(Path(folder))
            with patch.object(evaluate_sam_parts_test, 'frozen_inputs', return_value=frozen), \
                 patch.object(audit, 'render'), contextlib.redirect_stdout(io.StringIO()), \
                 patch.object(audit.merge, 'load_model') as load, \
                 patch.object(torch.cuda, 'is_available', side_effect=AssertionError('CPU phase touched CUDA')):
                audit.run(args)
                load.assert_not_called()
            partial = audit.experiment.read(args.output / 'partial_summary.json')
            self.assertFalse(partial['complete'])
            self.assertEqual(partial['results']['joint17']['val']['patients'], 10)
            self.assertNotIn('train_minus_val_volume_dice', partial['results']['fsdp_only'])
            hashes = {p: audit.views.digest(p) for p in args.merge_dir.rglob('*') if p.is_file()}
            args.phase = 'train'
            completed = []
            def inference(model, case, *unused):
                completed.append(case['case'])
                if len(completed) == 2:
                    raise RuntimeError('simulated interruption')
                return case['native_target'].copy(), {}, None
            with patch.object(evaluate_sam_parts_test, 'frozen_inputs', return_value=frozen), \
                 patch.object(audit, 'render'), contextlib.redirect_stdout(io.StringIO()), \
                 patch.object(torch.cuda, 'is_available', return_value=True), \
                 patch.object(torch.cuda, 'is_bf16_supported', return_value=True), \
                 patch.object(torch.cuda, 'empty_cache'), \
                 patch.dict(sys.modules, {'train_fsdp_research': SimpleNamespace(allocator_limit=lambda *a: None)}), \
                 patch.object(audit.merge, 'load_model'), \
                 patch.object(audit.merge, 'infer_fsdp', side_effect=inference):
                with self.assertRaisesRegex(RuntimeError, 'simulated interruption'):
                    audit.run(args)
            saved = args.output / 'fsdp_only/train_01.json'
            saved_hash = audit.views.digest(saved)
            calls = []
            def remaining(model, case, *unused):
                calls.append(case['case'])
                return case['native_target'].copy(), {}, None
            with patch.object(evaluate_sam_parts_test, 'frozen_inputs', return_value=frozen), \
                 patch.object(audit, 'render'), contextlib.redirect_stdout(io.StringIO()), \
                 patch.object(torch.cuda, 'is_available', return_value=True), \
                 patch.object(torch.cuda, 'is_bf16_supported', return_value=True), \
                 patch.object(torch.cuda, 'empty_cache'), \
                 patch.dict(sys.modules, {'train_fsdp_research': SimpleNamespace(allocator_limit=lambda *a: None)}), \
                 patch.object(audit.merge, 'load_model') as load, \
                 patch.object(audit.merge, 'infer_fsdp', side_effect=remaining):
                audit.run(args)
                self.assertEqual(load.call_count, 2)
            self.assertEqual(len(calls), 105)
            self.assertEqual(audit.views.digest(saved), saved_hash)
            self.assertEqual(hashes, {p: audit.views.digest(p) for p in hashes})
            report = audit.experiment.read(args.output / 'summary.json')
            self.assertTrue(report['complete'])
            self.assertFalse(report['test_images_read'])
            for arm in audit.ARMS:
                self.assertEqual(report['results'][arm]['train']['patients'], 53)
                self.assertEqual(report['results'][arm]['train_minus_val_volume_dice'], 0.)
            record = audit.experiment.read(saved)
            record['tp'] = 0
            audit.atomic_json(saved, record)
            with self.assertRaisesRegex(ValueError, 'do not reproduce'):
                audit.cached_result(saved.parent, bundle['rows'][0], report['checkpoints']['fsdp_only'])

    def test_launcher_cpu_first_gpu_filter_and_failure_boundaries(self):
        source = Path(__file__).resolve().parents[1] / 'scripts/launch_sam_fsdp_quality_audit.sh'
        for failure, expected in (('cpu', ['validation:']), ('gpu', ['validation:', 'selector:']),
                                  ('none', ['validation:', 'selector:', 'train:GPU-fixture'])):
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                (root / 'scripts').mkdir()
                (root / 'bin').mkdir()
                shutil.copy(source, root / 'scripts' / source.name)
                python = root / 'bin/python'
                python.write_text('''#!/usr/bin/env bash
if [[ "$*" == *"--phase validation"* ]]; then
  echo "validation:${CUDA_VISIBLE_DEVICES}" >> "$EVENTS"
  [[ "$FAIL_AT" != cpu ]]; exit $?
elif [[ "$*" == *fsdp_research_gpu.py* ]]; then
  echo "selector:" >> "$EVENTS"
  printf '%s\\n' "$@" > "$SELECTOR_ARGS"
  if [[ "$FAIL_AT" == gpu ]]; then exit 2; fi
  echo GPU-fixture; exit 0
elif [[ "$*" == *watch_sam_parts_test_process.py* ]]; then
  echo "train:${CUDA_VISIBLE_DEVICES}" >> "$EVENTS"; exit 0
fi
exit 1
''')
                python.chmod(0o755)
                result = subprocess.run(['bash', str(root / 'scripts' / source.name)],
                    env={**os.environ, 'CONDA_DEFAULT_ENV': 'fsdp-med3d', 'SAM_MERGE_AUDIT_DIR': str(root / 'merge'),
                         'EVENTS': str(root / 'events'), 'SELECTOR_ARGS': str(root / 'selector'), 'FAIL_AT': failure,
                         'GPU_ID': '0', 'ALLOW_GPU_SHARING': '1',
                         'PATH': str(root / 'bin') + os.pathsep + os.environ['PATH']},
                    capture_output=True, text=True, timeout=10)
                self.assertEqual((root / 'events').read_text().splitlines(), expected)
                self.assertEqual(result.returncode, 0 if failure == 'none' else 1 if failure == 'cpu' else 2)
                if failure != 'cpu':
                    selector = (root / 'selector').read_text().splitlines()
                    self.assertEqual(selector[selector.index('--exclude') + 1], '')
                    self.assertIn('--allow-sharing', selector)
                if failure != 'none':
                    self.assertFalse((root / 'logs/sam_fsdp_quality/latest.pid').exists())


if __name__ == '__main__':
    unittest.main()
