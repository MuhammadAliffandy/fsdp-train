import csv
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir()) / 'sam-parts-test-mpl'))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import numpy as np
import SimpleITK as sitk
import torch
import evaluate_sam_parts_test as evaluator
import fsdp_research_model


class TestInputs(unittest.TestCase):
    def test_naming_difference_is_recorded_only_when_class_has_zero_voxels(self):
        expected = {str(i): f'CLASS{i}' for i in range(1, 18)}
        expected.update({'2': 'RANC', '3': 'RSAC'})
        actual = {**expected, '3': 'RANC'}
        target = np.array([0, 1, 2, 2, 9], np.uint8)
        before = target.copy()
        differences = evaluator.verify_case_mapping(actual, expected, target, 'test_06')
        self.assertEqual(differences, [dict(label=3, source_name='RANC', training_name='RSAC', target_voxels=0)])
        np.testing.assert_array_equal(target, before)
        self.assertEqual(actual['3'], 'RANC')

    def test_name_difference_for_present_class_is_rejected(self):
        expected = {str(i): f'CLASS{i}' for i in range(1, 18)}
        for label in (1, 3, 9):
            actual = {**expected, str(label): 'DIFFERENT_STRUCTURE'}
            with self.subTest(label=label), self.assertRaisesRegex(ValueError, 'annotation review required'):
                evaluator.verify_case_mapping(actual, expected, np.array([0, label], np.uint8), 'test_06')

    def test_preflight_preserves_patient_and_records_unused_mapping_difference(self):
        from types import SimpleNamespace
        expected = {str(i): f'CLASS{i}' for i in range(1, 18)}
        actual = {**expected, '3': 'OTHER_NAME'}
        args = SimpleNamespace(manifest=Path('/fixture/manifest.json'), source_root=Path('/fixture/data'))
        record = dict(patient_id='example', source_image='example.nii.gz', source_label='example-label.nii.gz')
        with patch.object(evaluator, 'first_file', return_value=Path('/fixture/input.nii.gz')), \
             patch.object(evaluator, 'mapping_at', return_value=actual), \
             patch.object(evaluator, 'load_case', return_value=(None, dict(native_target=np.array([0, 2], np.uint8)))), \
             patch.object(evaluator.views, 'digest', return_value='checksum'):
            entries = evaluator.inspect_inputs(args, [record], expected)
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0]['class_voxels']['2'], 1)
        self.assertEqual(entries[0]['unused_class_mapping_differences'][0]['label'], 3)

    def test_original_mapping_requires_all_classes_and_no_duplicate_ids(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'colors.csv'
            with path.open('w', newline='') as stream:
                writer = csv.writer(stream)
                writer.writerow(['LabelValue', 'Name'])
                writer.writerows((i, f'class{i}') for i in range(1, 18))
            self.assertEqual(evaluator.mapping_at(path)['17'], 'CLASS17')
            with path.open('a') as stream:
                stream.write('1,other\n')
            with self.assertRaisesRegex(ValueError, 'Duplicate'):
                evaluator.mapping_at(path)

    def test_original_multiclass_target_counts_and_geometry_are_required(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            image = sitk.GetImageFromArray(np.linspace(-1000, 1000, 64).reshape(4,4,4).astype(np.int16))
            gt = np.zeros((4,4,4), np.uint8)
            gt.ravel()[:3] = [1,9,2]
            target = sitk.GetImageFromArray(gt)
            paths = dict(ct=str(root/'ct.nii.gz'), gt=str(root/'gt.nii.gz'))
            sitk.WriteImage(image, paths['ct'])
            sitk.WriteImage(target, paths['gt'])
            record = dict(right_voxels=1, left_voxels=1)
            _, case = evaluator.load_case(record, 'test_01', paths)
            self.assertIn(2, case['native_target'])
            with self.assertRaisesRegex(ValueError, 'counts differ'):
                evaluator.load_case(dict(right_voxels=2, left_voxels=1), 'test_01', paths)
            target.SetOrigin((3.,0.,0.))
            sitk.WriteImage(target, paths['gt'])
            with self.assertRaisesRegex(ValueError, 'geometry differs'):
                evaluator.load_case(record, 'test_01', paths)


class TestInference(unittest.TestCase):
    def test_staged_transfer_moves_children_before_parent_and_waits_for_gpu(self):
        model = torch.nn.Sequential(torch.nn.Linear(2, 3), torch.nn.Sequential(torch.nn.Linear(3, 1)))
        model.register_buffer('root_buffer', torch.tensor([1.]))
        original = {name: value.clone() for name, value in model.state_dict().items()}
        moved, stages = [], []
        with patch.object(torch.nn.Module, 'to', autospec=True,
                          side_effect=lambda module, device: moved.append(module) or module), \
             patch.object(torch.cuda, 'synchronize') as synchronize, \
             patch.object(torch.cuda, 'memory_allocated', return_value=32 * 2**20), \
             patch.object(torch.cuda, 'memory_reserved', return_value=64 * 2**20), \
             patch.object(evaluator.time, 'sleep') as sleep:
            result = evaluator.move_model(model, torch.device('cuda:0'), True, .1,
                                          lambda stage, **details: stages.append((stage, details)))
        self.assertIs(result, model)
        self.assertEqual(moved, [model[1][0], model[0], model])
        self.assertEqual(synchronize.call_count, 3)
        self.assertEqual(sleep.call_count, 2)
        self.assertEqual(stages[-1][1]['modules_completed'], 3)
        self.assertEqual(stages[-1][1]['gpu_allocated_mib'], 32.)
        for name, value in model.state_dict().items():
            torch.testing.assert_close(value, original[name], rtol=0, atol=0)

    def test_staged_cpu_noop_preserves_shared_parameters_and_output(self):
        layer = torch.nn.Linear(2, 2)
        model = torch.nn.Sequential(layer, layer).eval()
        example = torch.tensor([[1., 2.]])
        expected = model(example)
        with patch.object(evaluator.time, 'sleep') as sleep:
            result = evaluator.move_model(model, torch.device('cpu'), True, .1)
        self.assertIs(result[0].weight, result[1].weight)
        torch.testing.assert_close(result(example), expected, rtol=0, atol=0)
        sleep.assert_not_called()

    def fixture(self):
        native = dict(size=[4]*3, spacing=[.5]*3, origin=[0.]*3, direction=np.eye(3).ravel().tolist())
        gt = np.zeros((4,4,4), np.uint8)
        gt[0,0,0], gt[1,1,1] = 2,3
        case = dict(case='test_01', native=native, raw_native=gt.astype(float)-500, native_target=gt)
        proof = dict(plans={str(k): {} for k in evaluator.views.LABELS}, normalization={})
        return case, proof

    def test_frozen_five_click_inference_and_exclusive_class_composition(self):
        case, proof = self.fixture()
        calls = []
        def make_view(case, label, plan, norm):
            return dict(label=label, native=case['native'], metadata=dict(target_retention=1.))
        def run_sample(model, sample, device, seed):
            self.assertTrue(torch.is_inference_mode_enabled())
            label = sample['label']
            calls.append((label, seed))
            logits = torch.full((1,1,4,4,4), -20.)
            logits[0,0,0,0,0] = 1. if label == 2 else 2.
            return None, {5: dict(refined=logits)}
        with patch.object(evaluator.views, 'make_view', side_effect=make_view), \
             patch.object(fsdp_research_model, 'run_sample', side_effect=run_sample), \
             patch.object(evaluator.physical, 'restore_logits', side_effect=lambda a,s:a), \
             patch.object(torch.cuda, 'synchronize'), \
             patch.object(torch.cuda, 'empty_cache') as release, \
             patch.object(torch.cuda, 'memory_allocated', return_value=0), \
             patch.object(torch.cuda, 'memory_reserved', return_value=0), \
             patch.object(torch.cuda, 'max_memory_allocated', return_value=1024), \
             patch.object(evaluator.time, 'sleep') as sleep:
            result = evaluator.compose_prediction(None, case, proof, torch.device('cuda:0'), 2026, 1,
                                                   class_pause_seconds=.5, release_cache=True)
        self.assertEqual(sleep.call_count, 2)
        self.assertEqual(release.call_count, 2)
        self.assertEqual(calls, [(2,2128), (3,2129)])
        self.assertEqual(result[0,0,0], 3)
        self.assertEqual(np.count_nonzero(result), 1)

    def test_truncated_test_roi_fails_without_grid_retuning(self):
        case, proof = self.fixture()
        with patch.object(evaluator.views, 'make_view', return_value=dict(metadata=dict(target_retention=.9))):
            with self.assertRaisesRegex(ValueError, 'no grid retuning'):
                evaluator.compose_prediction(None, case, proof, torch.device('cpu'), 2026, 1)

    def test_partial_frozen_field_scores_full_gt_and_records_false_negatives(self):
        raw = np.linspace(-1000, 1000, 32**3).reshape((32,) * 3).astype(np.float32)
        truth = np.zeros(raw.shape, np.uint8)
        truth[4:28, 4:28, 4:28] = 2
        native = dict(size=[32] * 3, spacing=[.5] * 3, origin=[0.] * 3,
                      direction=np.eye(3).ravel().tolist())
        case = dict(case='test_03', native=native, raw_native=raw, native_target=truth)
        plan = dict(shape=[64] * 3, spacing=[.1] * 3)
        proof = dict(plans={'2': plan}, normalization=dict(clip_lower=-2000., clip_upper=2000., mean=0., std=500.))
        coverage = []
        def run_sample(model, sample, device, seed):
            self.assertEqual(sample['grid']['size'], [64] * 3)
            np.testing.assert_allclose(sample['grid']['spacing'], [.1] * 3)
            return None, {5: dict(refined=sample['target'].float() * 20 - 10)}
        with patch.object(fsdp_research_model, 'run_sample', side_effect=run_sample):
            prediction = evaluator.compose_prediction(None, case, proof, torch.device('cpu'), 2026, 3,
                                                     allow_partial_fov=True, coverage_rows=coverage)
        rows = evaluator.measure('test_03', truth, prediction, {'2': 'PART2'}, native['spacing'], lambda *a: {})
        self.assertEqual(rows[0]['target_voxels'], 24**3)
        self.assertGreater(rows[0]['fn'], 0)
        self.assertLess(rows[0]['volume_dice'], 1.)
        self.assertGreater(coverage[0]['target_voxels_outside_detail_field'], 0)
        self.assertEqual(coverage[0]['full_target_voxels'], 24**3)
        self.assertEqual(plan, dict(shape=[64] * 3, spacing=[.1] * 3))

    def test_partial_policy_still_rejects_missing_native_gt(self):
        sample = dict(case='test_03', class_id=12, native_target=np.array([True]),
                      metadata=dict(target_retention=.5, full_target_voxels=2))
        with self.assertRaisesRegex(ValueError, 'Native scoring patch lost'):
            evaluator.check_view_coverage(sample, True)

    def test_metric_uses_final_map_and_excludes_fsdp(self):
        case, _ = self.fixture()
        prediction = case['native_target'].copy()
        prediction[0,0,0] = 3
        case['native_target'][2,2,2] = 1
        rows = evaluator.measure('test_01', case['native_target'], prediction,
                                 {'2':'A', '3':'B'}, [.5]*3,
                                 lambda *args:dict(surface_dice_1mm=0., surface_dice_0_5mm=0.))
        self.assertEqual([r['label'] for r in rows], [2,3])
        self.assertEqual(rows[0]['volume_dice'], 0.)
        self.assertAlmostEqual(rows[1]['volume_dice'], 2/3)


class TestLauncherAndReport(unittest.TestCase):
    def test_memory_budget_reaches_both_gpu_selector_and_evaluator(self):
        import shutil
        import subprocess
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'scripts').mkdir()
            source = root / 'source'
            (source / 'labelsTr').mkdir(parents=True)
            (source / 'ColorTable').mkdir()
            launcher = Path(__file__).resolve().parents[1] / 'scripts/launch_sam_parts_test_nohup.sh'
            shutil.copy(launcher, root / 'scripts' / launcher.name)
            binary = root / 'bin'
            binary.mkdir()
            python = binary / 'python'
            python.write_text('#!/usr/bin/env bash\n'
                              'if [[ "$*" == *prepare_sam_parts_test_cache.py* ]]; then\n'
                              '  printf "%s\\n" cache >> "$CAPTURE_ORDER"\n'
                              '  printf "%s\\n" "$CUDA_VISIBLE_DEVICES" > "$CAPTURE_CACHE_CUDA"\n'
                              '  exit 0\n'
                              'fi\n'
                              'if [[ "$*" == *fsdp_research_gpu.py* ]]; then\n'
                              '  printf "%s\\n" gpu >> "$CAPTURE_ORDER"\n'
                              '  printf "%s\\n" "$@" > "$CAPTURE_GPU_ARGS"\n'
                              '  printf "%s\\n" GPU-fixture\n'
                              '  exit 0\n'
                              'fi\n'
                              'printf "%s\\n" evaluation >> "$CAPTURE_ORDER"\n'
                              'printf "%s\\n" "$FSDP_RESEARCH_GPU_MEMORY_GIB" "$OMP_NUM_THREADS" "$@" > "$CAPTURE_EVAL_ARGS"\n')
            python.chmod(0o755)
            env = {**os.environ, 'PATH': str(binary) + os.pathsep + os.environ['PATH'],
                   'FSDP_SOURCE_ROOT': str(source), 'CONDA_DEFAULT_ENV': 'fsdp-med3d',
                   'SAM_TEST_GPU_MEMORY_GIB': '8', 'SAM_TEST_CPU_THREADS': '2',
                   'SAM_TEST_RELEASE_CACHE': '1', 'CAPTURE_GPU_ARGS': str(root / 'gpu_args'),
                   'CAPTURE_EVAL_ARGS': str(root / 'eval_args'), 'SAM_TEST_USE_CACHE': '1',
                   'SAM_TEST_ALLOW_PARTIAL_FOV': '1',
                   'GPU_ID': '0', 'EXCLUDE_GPU_IDS': '',
                   'CAPTURE_ORDER': str(root / 'order'), 'CAPTURE_CACHE_CUDA': str(root / 'cache_cuda')}
            result = subprocess.run(['bash', str(root / 'scripts' / launcher.name)], env=env,
                                    capture_output=True, text=True, timeout=15)
            self.assertEqual(result.returncode, 0, result.stderr)
            selection = (root / 'gpu_args').read_text().splitlines()
            self.assertEqual(selection[selection.index('--memory-budget-gib') + 1], '8')
            self.assertEqual(selection[selection.index('--gpu-id') + 1], '0')
            self.assertEqual(selection[selection.index('--exclude') + 1], '')
            evaluation = (root / 'eval_args').read_text().splitlines()
            self.assertEqual(evaluation[:2], ['8', '2'])
            self.assertIn('--release-cache', evaluation)
            self.assertIn('--cache-dir', evaluation)
            self.assertIn('--allow-partial-fov', evaluation)
            self.assertEqual((root / 'order').read_text().splitlines(), ['cache', 'gpu', 'evaluation'])
            self.assertEqual((root / 'cache_cuda').read_text().strip(), '')

    def test_stage_records_survive_before_patient_finishes(self):
        import json
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            evaluator.record_stage(root, 'loading_checkpoint_cpu')
            evaluator.record_stage(root, 'class_inference', case='test_01', label=2)
            record = json.loads((root / 'progress.json').read_text())
            self.assertFalse(record['complete'])
            self.assertEqual(record['stage'], 'class_inference')
            self.assertEqual(record['optimizer_updates'], 0)
            self.assertEqual(record['case'], 'test_01')
            self.assertFalse((root / 'progress.json.tmp').exists())

    def test_gpu_selection_failure_never_starts_evaluation(self):
        import shutil
        import subprocess
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            scripts = root / 'scripts'
            scripts.mkdir()
            source = root / 'source'
            (source / 'labelsTr').mkdir(parents=True)
            (source / 'ColorTable').mkdir()
            launcher = Path(__file__).resolve().parents[1] / 'scripts/launch_sam_parts_test_nohup.sh'
            shutil.copy(launcher, scripts / launcher.name)
            binary = root / 'bin'
            binary.mkdir()
            python = binary / 'python'
            python.write_text('#!/usr/bin/env bash\n'
                              'if [[ "$*" == *fsdp_research_gpu.py* ]]; then exit 2; fi\n'
                              'touch evaluator_started\n')
            python.chmod(0o755)
            env = {**os.environ, 'PATH': str(binary)+os.pathsep+os.environ['PATH'],
                   'FSDP_SOURCE_ROOT': str(source), 'CONDA_DEFAULT_ENV': 'fsdp-med3d'}
            result = subprocess.run(['bash', str(scripts/launcher.name)], env=env, capture_output=True, text=True)
            self.assertEqual(result.returncode, 2)
            self.assertFalse((root/'evaluator_started').exists())
            self.assertFalse((root/'logs/sam_parts_test/latest.pid').exists())

    def test_test_gallery_does_not_claim_validation_or_no_test_access(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            patient = dict(case='test_01', volume_dice=.5, overview='view.png', classes=[])
            evaluator.plots.gallery(root, [patient], {}, .5, .6, None, split='test')
            markup = (root/'index.html').read_text()
            self.assertIn('assisted test', markup)
            self.assertNotIn('Test data were not inspected', markup)
            self.assertNotIn('validation visual review', markup)


if __name__ == '__main__':
    unittest.main()
