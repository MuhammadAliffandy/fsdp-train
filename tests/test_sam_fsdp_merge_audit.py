import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import audit_sam_fsdp_merge as audit
import fsdp_research_model


class MergeAuditTests(unittest.TestCase):
    def fixture(self):
        gt = np.zeros((4, 4, 4), np.uint8)
        gt.ravel()[:3] = [1, 9, 2]
        native = dict(size=[4] * 3, spacing=[.5] * 3, origin=[0.] * 3,
                      direction=np.eye(3).ravel().tolist())
        return dict(case='val_01', native_target=gt, native=native), {str(i): f'CLASS{i}' for i in range(18)}

    def test_separates_true_positive_loss_and_false_positive_removal(self):
        case, mapping = self.fixture()
        before = np.zeros((4, 4, 4), np.uint8)
        before.ravel()[:5] = [1, 9, 1, 1, 1]
        after = np.zeros_like(before)
        after.ravel()[:5] = [1, 2, 2, 2, 2]
        result = audit.compare(case, before, {1: before == 1, 9: before == 9}, after, mapping)
        self.assertEqual(result['true_fsdp_voxels_lost'], 1)
        self.assertEqual(result['false_fsdp_voxels_removed'], 3)
        self.assertEqual(result['conflicts'][0]['label'], 2)
        self.assertGreater(result['delta_after_minus_before'], 0.)
        self.assertEqual(result['before']['tp'], 2)
        self.assertEqual(result['after']['tp'], 1)

    def test_nonreproducing_saved_final_map_is_rejected(self):
        case, mapping = self.fixture()
        before = np.zeros((4, 4, 4), np.uint8)
        after = np.zeros_like(before)
        after[0, 0, 0] = 1
        with self.assertRaisesRegex(ValueError, 'not a subset'):
            audit.compare(case, before, {1: before == 1, 9: before == 9}, after, mapping)
        expected = audit.experiment.score_case(case, case['native_target'], mapping, lambda *a: {})
        audit.verify_saved_scores(case, case['native_target'], expected)
        changed = case['native_target'].copy()
        changed[0, 0, 0] = 2
        with self.assertRaisesRegex(ValueError, 'confusion counts'):
            audit.verify_saved_scores(case, changed, expected)

    def test_default_replay_runs_only_two_fsdp_classes_and_preserves_seed(self):
        case, _ = self.fixture()
        calls = []
        with tempfile.TemporaryDirectory() as folder:
            cache = Path(folder)
            entries = []
            for label in (1, 2, 9):
                sample = dict(case='val_01', class_id=label, native=case['native'])
                record = audit.experiment.save_tensor(cache, f'class{label}.pt', sample)
                entries.append(dict(label=label, **record))
            def inference(model, sample, device, seed):
                self.assertTrue(torch.is_inference_mode_enabled())
                calls.append((sample['class_id'], seed))
                value = torch.full((1, 1, 4, 4, 4), -10.)
                value[0, 0, 0, 0, 0] = 2. if sample['class_id'] == 1 else 3.
                return None, {5: dict(refined=value)}
            with patch.object(fsdp_research_model, 'run_sample', side_effect=inference), \
                 patch.object(audit.physical, 'restore_logits', side_effect=lambda value, sample: value):
                before, sides, final = audit.infer_fsdp(None, case, entries, cache, torch.device('cpu'), False, lambda *a, **k: None)
            self.assertEqual(calls, [(1, 2127), (9, 2135)])
            self.assertEqual(before[0, 0, 0], 9)
            self.assertTrue(sides[1][0, 0, 0] and sides[9][0, 0, 0])
            self.assertIsNone(final)
            calls.clear()
            with patch.object(fsdp_research_model, 'run_sample', side_effect=inference), \
                 patch.object(audit.physical, 'restore_logits', side_effect=lambda value, sample: value):
                before, _, final = audit.infer_fsdp(None, case, entries, cache, torch.device('cpu'), True, lambda *a, **k: None)
            self.assertEqual(calls, [(1, 2127), (2, 2128), (9, 2135)])
            self.assertEqual(before[0, 0, 0], 9)
            self.assertEqual(final[0, 0, 0], 2)

    def test_gpu_failure_never_launches_audit(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'scripts').mkdir()
            (root / 'bin').mkdir()
            launcher = Path(__file__).resolve().parents[1] / 'scripts/launch_sam_fsdp_merge_audit.sh'
            shutil.copy(launcher, root / 'scripts' / launcher.name)
            python = root / 'bin/python'
            python.write_text('#!/usr/bin/env bash\nif [[ "$*" == *fsdp_research_gpu.py* ]]; then exit 2; fi\ntouch unexpected_audit\n')
            python.chmod(0o755)
            result = subprocess.run(['bash', str(root / 'scripts' / launcher.name)],
                env={**os.environ, 'CONDA_DEFAULT_ENV': 'fsdp-med3d', 'PATH': str(root / 'bin') + os.pathsep + os.environ['PATH']},
                capture_output=True, text=True, timeout=10)
            self.assertEqual(result.returncode, 2)
            self.assertFalse((root / 'unexpected_audit').exists())
            self.assertFalse((root / 'logs/sam_fsdp_merge_audit/latest.pid').exists())

    def completed_fixture(self, root):
        case, mapping = self.fixture()
        before = case['native_target'].copy()
        before[before == 2] = 0
        before[0, 0, 3] = 1
        after = case['native_target'].copy()
        after[0, 0, 1] = 2
        after[0, 0, 3] = 2
        expected = audit.experiment.score_case(case, after, mapping, lambda *a: {})
        folder = root / 'fsdp_only'
        folder.mkdir()
        source = root / 'source_prediction.nii.gz'
        audit.physical.sitk.WriteImage(audit.physical.image_xyz(after, case['native']), str(source), True)
        patient = audit.compare(case, before, {1: before == 1, 9: before == 9}, after, mapping)
        patient['source_prediction_sha256'] = audit.views.digest(source)
        lost = np.isin(before, (1, 9)) & np.isin(case['native_target'], (1, 9)) & ~np.isin(after, (1, 9))
        gt = np.where(np.isin(case['native_target'], (1, 9)), case['native_target'], 0)
        for name, mask in (('fsdp_before', before), ('prediction17_after', after), ('fsdp_gt', gt),
                           ('true_fsdp_lost_to_other_classes', lost.astype(np.uint8))):
            audit.physical.sitk.WriteImage(audit.physical.image_xyz(mask, case['native']),
                                         str(folder / f'val_01_{name}.nii.gz'), True)
        audit.atomic_json(folder / 'val_01.json', patient)
        return case, expected, source, patient

    def test_resume_validates_completed_legacy_masks_without_overwriting_source(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            case, expected, source, original = self.completed_fixture(root)
            before = {p.name: audit.views.digest(p) for p in (root / 'fsdp_only').iterdir()}
            patient, files = audit.load_completed_case(root, 'fsdp_only', case, expected, source, 'frozen-checkpoint')
            self.assertEqual(patient['before'], original['before'])
            self.assertEqual(len(files), 4)
            self.assertTrue(patient['resumed_legacy_side_metrics'])
            self.assertEqual(patient['checkpoint_sha256'], 'frozen-checkpoint')
            self.assertEqual(before, {p.name: audit.views.digest(p) for p in (root / 'fsdp_only').iterdir()})
            (root / 'fsdp_only/val_01_fsdp_before.nii.gz').unlink()
            self.assertIsNone(audit.load_completed_case(root, 'fsdp_only', case, expected, source, 'frozen-checkpoint'))

    def test_resume_rejects_inconsistent_conflict_counts(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            case, expected, source, patient = self.completed_fixture(root)
            patient['true_fsdp_voxels_lost'] += 1
            audit.atomic_json(root / 'fsdp_only/val_01.json', patient)
            with self.assertRaisesRegex(ValueError, 'displacement counts differ'):
                audit.load_completed_case(root, 'fsdp_only', case, expected, source, 'frozen-checkpoint')


if __name__ == '__main__':
    unittest.main()
