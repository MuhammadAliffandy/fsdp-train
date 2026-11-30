import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import SimpleITK as sitk


spec = importlib.util.spec_from_file_location('test_gt_audit', Path(__file__).resolve().parents[1] / 'scripts/audit_test_ground_truth.py')
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


class GroundTruthAuditTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.record = dict(foreground_voxels=2, right_voxels=1, left_voxels=1)
        self.ct = sitk.GetImageFromArray(np.zeros((3, 4, 5), np.int16))

    def mask(self, data):
        image = sitk.GetImageFromArray(data)
        image.CopyInformation(self.ct)
        path = self.root / 'mask.nii.gz'
        sitk.WriteImage(image, str(path))
        return path

    def test_no_match_and_empty_mask_are_different(self):
        missing = audit.inspect_mask(self.root / 'missing.nii.gz', 'original', self.record, self.ct)
        empty = audit.inspect_mask(self.mask(np.zeros((3, 4, 5), np.uint8)), 'processed', self.record, self.ct)
        self.assertEqual(missing['status'], 'file_not_found')
        self.assertEqual(empty['status'], 'empty_background_mask')

    def test_binary_mask_checks_manifest_count(self):
        data = np.zeros((3, 4, 5), np.uint8)
        data.ravel()[:2] = 1
        result = audit.inspect_mask(self.mask(data), 'processed', self.record, self.ct)
        self.assertEqual(result['status'], 'binary_only_not_other_parts_gt')
        self.assertTrue(result['fsdp_count_matches_manifest'])
        data.ravel()[2] = 1
        self.assertFalse(audit.inspect_mask(self.mask(data), 'processed', self.record, self.ct)['fsdp_count_matches_manifest'])

    def test_multiclass_counts_and_geometry_checked(self):
        data = np.zeros((3, 4, 5), np.uint8)
        data.ravel()[:4] = [1, 9, 2, 17]
        path = self.mask(data)
        result = audit.inspect_mask(path, 'original', self.record, self.ct)
        self.assertEqual(result['other_parts_voxels'], 2)
        self.assertTrue(result['fsdp_count_matches_manifest'])
        moved = sitk.Image(self.ct)
        moved.SetOrigin((10., 0., 0.))
        self.assertFalse(audit.inspect_mask(path, 'original', self.record, moved)['geometry_matches_ct'])

    def manifest(self):
        rows = [dict(patient_id=str(i), split='test', source_image=f'/missing/{i}.nii.gz',
                     source_label=f'/missing/{i}-label.nii.gz', **self.record) for i in range(20)]
        rows += [dict(patient_id='train_id', split='train'), dict(patient_id='val_id', split='val')]
        return dict(cases=rows, splits=dict(train=['train_id'], val=['val_id'], test=[str(i) for i in range(20)]))

    def test_split_overlap_rejected(self):
        manifest = self.manifest()
        manifest['splits']['train'].append('0')
        with self.assertRaisesRegex(ValueError, 'disjoint'):
            audit.test_records(manifest)

    def test_processed_filename_uses_patient_id_without_label_suffix(self):
        base = self.root / 'data/processed/private/fsdp'
        folder = base / 'test/ct_private/labelsTr'
        folder.mkdir(parents=True)
        manifest = self.manifest()
        path = base / 'manifest.json'
        path.write_text(json.dumps(manifest))
        data = np.zeros((3, 4, 5), np.uint8)
        data.ravel()[:2] = 1
        sitk.WriteImage(sitk.GetImageFromArray(data), str(folder / '0.nii.gz'))
        report = audit.audit(self.root, path, self.root / 'source')
        row = next(p for p in report['patients'] if p['patient_id'] == '0')
        processed = next(m for m in row['masks'] if m['role'] == 'processed_fsdp_binary')
        self.assertTrue(processed['exists'])
        self.assertTrue(processed['fsdp_count_matches_manifest'])
        self.assertEqual(report['test_patients'], 20)


if __name__ == '__main__':
    unittest.main()
