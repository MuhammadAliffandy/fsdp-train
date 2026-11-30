import csv
import os
from pathlib import Path
import sys
import tempfile
import shutil
import subprocess
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import SimpleITK as sitk
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import evaluate_sam_parts_test as evaluator
import fsdp_research_model
import sam_parts_test_cache as cache


def small_view(case, label, plan, norm):
    target = case['native_target'] == label
    value = torch.from_numpy(target.astype(np.uint8))[None, None]
    return dict(case=case['case'], class_id=label, name=f'{case["case"]}_C{label:02d}',
                image=torch.from_numpy(case['raw_native'].astype(np.float32))[None, None],
                target=value, valid=torch.ones_like(value, dtype=torch.bool),
                native=case['native'], grid=case['native'], native_target=target,
                metadata=dict(target_retention=1.), raw_native=case['raw_native'])


class TestCache(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        source = self.root / 'source'
        for name in ('imagesTr', 'labelsTr', 'ColorTable'):
            (source / name).mkdir(parents=True)
        self.args = SimpleNamespace(run_dir=self.root / 'run', source_root=source,
                                    manifest=self.root / 'processed/manifest.json',
                                    output=self.root / 'cache', cpu_threads=1, resume=True)
        mapping = {'0': 'BACKGROUND', **{str(i): f'PART{i}' for i in range(1, 18)}}
        self.config = dict(mapping=mapping, audit_sha256='frozen-audit')
        self.summary = dict(checkpoint_sha256='frozen-weights')
        self.proof = dict(manifest_sha256='frozen-manifest',
                          prepared_path=str(self.root / 'original/preprocessing/prepared.json'),
                          plans={str(k): {} for k in cache.views.LABELS}, normalization={})
        self.records = []
        for index in range(1, 21):
            identifier = f'fixture{index:02d}'
            image = sitk.GetImageFromArray(np.linspace(-1000, 800, 512).reshape(8, 8, 8).astype(np.int16))
            target = np.zeros((8, 8, 8), np.uint8)
            target.ravel()[:4] = [1, 9, 2, 3]
            gt = sitk.GetImageFromArray(target)
            for img in (image, gt):
                img.SetSpacing((.5, .6, 1.))
                img.SetOrigin((-3., 4., 9.))
            sitk.WriteImage(image, str(source / f'imagesTr/{identifier}.nii.gz'))
            sitk.WriteImage(gt, str(source / f'labelsTr/{identifier}-label.nii.gz'))
            with (source / f'ColorTable/{identifier}_ColorTable.csv').open('w', newline='') as stream:
                writer = csv.writer(stream)
                writer.writerow(['LabelValue', 'Name'])
                writer.writerows((i, mapping[str(i)]) for i in range(1, 18))
            self.records.append(dict(patient_id=identifier, source_image=f'{identifier}.nii.gz',
                                     source_label=f'{identifier}-label.nii.gz', right_voxels=1, left_voxels=1))

    def prepare(self):
        with patch.object(evaluator, 'frozen_inputs', return_value=(
                self.config, self.summary, self.proof, {}, self.records)), \
             patch.object(cache.views, 'make_view', side_effect=small_view), \
             patch.object(torch.cuda, '_lazy_init', side_effect=AssertionError('CPU preparation touched CUDA')):
            return cache.prepare(self.args)

    def test_twenty_patient_cache_preserves_native_data_and_inference_composition(self):
        prepared = self.prepare()
        self.assertTrue(prepared['complete'])
        self.assertFalse(prepared['gpu_used'])
        self.assertEqual(len(prepared['patients']), 20)
        self.assertEqual(sum(len(p['views']) for p in prepared['patients']), 40)
        patient, source = prepared['patients'][0], prepared['inputs'][0]
        original_image, original = evaluator.load_case(self.records[0], 'test_01', source['paths'])
        cached_image, cached_case = cache.load_native(self.args.output, patient)
        self.assertEqual(evaluator.physical.geometry(cached_image), evaluator.physical.geometry(original_image))
        for name in ('raw_native', 'native_target'):
            np.testing.assert_array_equal(cached_case[name], original[name])
        calls = []

        def run_sample(model, sample, device, seed):
            calls.append((sample['class_id'], seed))
            return None, {5: dict(refined=sample['target'].float() * 2 - 1)}

        with patch.object(fsdp_research_model, 'run_sample', side_effect=run_sample), \
             patch.object(evaluator.physical, 'restore_logits', side_effect=lambda a, s: a), \
             patch.object(evaluator.views, 'make_view', side_effect=small_view):
            direct = evaluator.compose_prediction(None, original, self.proof, torch.device('cpu'), 2026, 1)
        direct_calls = calls[:]
        calls.clear()
        with patch.object(fsdp_research_model, 'run_sample', side_effect=run_sample), \
             patch.object(evaluator.physical, 'restore_logits', side_effect=lambda a, s: a), \
             patch.object(evaluator.views, 'make_view', side_effect=AssertionError('Cached inference rebuilt an ROI')):
            cached = evaluator.compose_prediction(None, cached_case, self.proof, torch.device('cpu'), 2026, 1,
                sample_loader=lambda label: cache.load_sample(self.args.output, patient, label))
        np.testing.assert_array_equal(direct, cached)
        self.assertEqual(calls, direct_calls)
        self.assertEqual(calls, [(2, 2128), (3, 2129)])

    def test_resume_keeps_completed_patient_and_only_rebuilds_unfinished_patients(self):
        save = cache.save_tensor

        def interrupted(root, relative, value):
            if relative == 'native/test_02.pt':
                raise RuntimeError('simulated interruption')
            return save(root, relative, value)

        with patch.object(cache, 'save_tensor', side_effect=interrupted):
            with self.assertRaisesRegex(RuntimeError, 'simulated interruption'):
                self.prepare()
        completed_path = self.args.output / 'samples/test_01_C02.pt'
        before = completed_path.stat().st_mtime_ns
        self.assertFalse((self.args.output / 'prepared.json').exists())
        self.prepare()
        self.assertEqual(completed_path.stat().st_mtime_ns, before)
        self.assertTrue(cache.read(self.args.output / 'prepared.json')['complete'])

    def test_corruption_contract_changes_and_missing_class_are_rejected(self):
        prepared = self.prepare()
        identity = cache.contract(self.config, self.summary, self.proof)
        changed = {**identity, 'checkpoint_sha256': 'different-checkpoint'}
        with self.assertRaisesRegex(ValueError, 'contract/cohort'):
            cache.validate_cache(self.args.output, changed, self.records)
        broken = cache.read(self.args.output / 'prepared.json')
        broken['patients'][0]['views'].pop()
        cache.atomic_json(self.args.output / 'prepared.json', broken)
        with self.assertRaisesRegex(ValueError, 'class coverage'):
            cache.validate_cache(self.args.output, identity, self.records)
        cache.atomic_json(self.args.output / 'prepared.json', prepared)
        path = self.args.output / prepared['patients'][0]['views'][0]['file']
        path.write_bytes(b'damaged cache')
        with self.assertRaisesRegex(ValueError, 'checksum changed'):
            cache.validate_cache(self.args.output, identity, self.records)

    def test_real_preprocessing_tensors_roundtrip_without_changes(self):
        rng = np.random.default_rng(2026)
        raw = rng.normal(-500, 250, (32, 40, 48)).astype(np.float32)
        truth = np.zeros(raw.shape, np.uint8)
        truth[12:20, 15:25, 18:30] = 2
        native = dict(size=list(raw.shape), spacing=[.5] * 3, origin=[0.] * 3,
                      direction=np.eye(3).ravel().tolist())
        case = dict(case='test_01', raw_native=raw, native_target=truth, native=native)
        norm = dict(clip_lower=-2000., clip_upper=3000., mean=-500., std=300.)
        sample = cache.views.make_view(case, 2, dict(shape=[64] * 3, spacing=[.25] * 3), norm)
        sample.pop('raw_native')
        self.args.output.mkdir()
        entry = cache.save_tensor(self.args.output, 'samples/test_01_C02.pt', sample)
        patient = dict(case='test_01', views=[dict(label=2, **entry)])
        restored = cache.load_sample(self.args.output, patient, 2)
        for key, value in sample.items():
            if torch.is_tensor(value):
                torch.testing.assert_close(restored[key], value, rtol=0, atol=0)
            elif isinstance(value, np.ndarray):
                np.testing.assert_array_equal(restored[key], value)
            else:
                self.assertEqual(restored[key], value)

    def test_preparation_failure_stops_launcher_before_gpu_selection(self):
        self.args.allow_partial_fov = False
        project = self.root / 'launcher'
        (project / 'scripts').mkdir(parents=True)
        binary = project / 'bin'
        binary.mkdir()
        launcher = Path(__file__).resolve().parents[1] / 'scripts/launch_sam_parts_test_nohup.sh'
        shutil.copy(launcher, project / 'scripts' / launcher.name)
        python = binary / 'python'
        python.write_text('#!/usr/bin/env bash\n'
                          'if [[ "$*" == *prepare_sam_parts_test_cache.py* ]]; then exit 3; fi\n'
                          'touch "$UNEXPECTED_GPU_CALL"\n')
        python.chmod(0o755)
        marker = project / 'gpu_called'
        env = {**os.environ, 'PATH': str(binary) + os.pathsep + os.environ['PATH'],
               'CONDA_DEFAULT_ENV': 'fsdp-med3d', 'FSDP_SOURCE_ROOT': str(self.args.source_root),
               'SAM_TEST_USE_CACHE': '1', 'UNEXPECTED_GPU_CALL': str(marker)}
        result = subprocess.run(['bash', str(project / 'scripts' / launcher.name)], env=env,
                                capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 3, result.stderr)
        self.assertFalse(marker.exists())
        self.assertFalse((project / 'logs/sam_parts_test/latest.pid').exists())

    def test_full_target_policy_is_bound_to_prepared_cache(self):
        self.args.allow_partial_fov = True
        def complete_view(case, label, plan, norm):
            sample = small_view(case, label, plan, norm)
            sample['metadata']['full_target_voxels'] = int(sample['native_target'].sum())
            return sample
        with patch.object(evaluator, 'frozen_inputs', return_value=(
                self.config, self.summary, self.proof, {}, self.records)), \
             patch.object(cache.views, 'make_view', side_effect=complete_view):
            result = cache.prepare(self.args)
        self.assertTrue(result['contract']['allow_partial_fov'])
        self.assertEqual(result['patients'][0]['views'][0]['coverage']['full_target_voxels'], 1)
        with self.assertRaisesRegex(ValueError, 'contract/cohort'):
            cache.validate_cache(self.args.output, cache.contract(self.config, self.summary, self.proof), self.records)


if __name__ == '__main__':
    unittest.main()
