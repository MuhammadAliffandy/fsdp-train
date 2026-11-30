import csv
import json
from pathlib import Path
import tarfile
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import SimpleITK as sitk
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import export_test_ct_gt as exporter


class TestCTGTExport(unittest.TestCase):
    def test_binary_fsdp_mask_cannot_be_exported_as_multiclass_gt(self):
        with self.assertRaisesRegex(ValueError, 'counts differ|binary FSDP'):
            exporter.verify_gt(dict(right_voxels=1, left_voxels=0), np.array([0, 1], np.uint8))

    def test_all_twenty_pairs_preserved_in_tar_with_source_hashes(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source, data, run = root / 'source', root / 'processed', root / 'run'
            (source / 'labelsTr').mkdir(parents=True)
            (source / 'ColorTable').mkdir()
            (data / 'test/ct_private/imagesTr').mkdir(parents=True)
            run.mkdir()
            mapping = {str(i): f'CLASS{i}' for i in range(18)}
            (run / 'config.json').write_text(json.dumps(dict(mapping=mapping)))
            rows = []
            for index in range(20):
                patient = str(index)
                ct = data / f'test/ct_private/imagesTr/{patient}.nii.gz'
                gt = source / f'labelsTr/{patient}-label.nii.gz'
                image = sitk.GetImageFromArray(np.arange(64, dtype=np.int16).reshape(4, 4, 4) - 1000)
                labels = np.zeros((4, 4, 4), np.uint8)
                labels.ravel()[:3] = [1, 9, 2]
                sitk.WriteImage(image, str(ct))
                sitk.WriteImage(sitk.GetImageFromArray(labels), str(gt))
                with (source / f'ColorTable/{patient}_ColorTable.csv').open('w', newline='') as stream:
                    writer = csv.writer(stream)
                    writer.writerow(['LabelValue', 'Name'])
                    writer.writerows((i, f'CLASS{i}') for i in range(1, 18))
                rows.append(dict(patient_id=patient, split='test', source_image=str(ct), source_label=str(gt),
                                 right_voxels=1, left_voxels=1))
            manifest = dict(cases=rows, splits=dict(train=[], val=[], test=[str(i) for i in range(20)]))
            path = data / 'manifest.json'
            path.write_text(json.dumps(manifest))
            args = SimpleNamespace(source_root=source, manifest=path, run_dir=run, output=root / 'output', no_figures=True)
            with patch.object(exporter.shutil, 'disk_usage', return_value=SimpleNamespace(free=10 * 2**30)):
                exporter.export(args)
            result = json.loads((args.output / 'summary.json').read_text())
            self.assertTrue(result['complete'])
            self.assertFalse(result['predictions_generated'])
            self.assertEqual(len(result['patients']), 20)
            with tarfile.open(args.output / 'test_ct_gt_all20.tar') as archive:
                self.assertEqual(sum(name.endswith('/ct.nii.gz') for name in archive.getnames()), 20)
                self.assertEqual(sum(name.endswith('/gt_all17.nii.gz') for name in archive.getnames()), 20)
                for patient in result['patients']:
                    for role in ('ct', 'gt_all17'):
                        item = patient['files'][role]
                        import hashlib
                        content = archive.extractfile(item['file']).read()
                        self.assertEqual(hashlib.sha256(content).hexdigest(), item['sha256'])
            self.assertFalse((args.output / 'test_ct_gt_all20.tar.partial').exists())


if __name__ == '__main__':
    unittest.main()
