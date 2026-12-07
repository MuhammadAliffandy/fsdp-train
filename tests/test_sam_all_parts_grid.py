from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import sam_all_parts_grid as grids


class GridTests(unittest.TestCase):
    def test_label_only_probe_matches_existing_preprocessing_on_native_geometry(self):
        raw = np.linspace(-1000, 1000, 32**3).reshape((32,) * 3).astype(np.float32)
        target = np.zeros(raw.shape, np.uint8)
        target[5:15, 8:19, 11:22] = 1
        native = dict(size=[32] * 3, spacing=[.5, .75, 1.1], origin=[4., -3., 9.],
                      direction=[0., -1., 0., 1., 0., 0., 0., 0., 1.])
        case = dict(case='train_26', raw_native=raw, native_target=target, native=native)
        norm = dict(clip_lower=-2000., clip_upper=2000., mean=-500., std=500.)
        image = grids.physical.image_xyz(raw, native)
        for phase in ([0.] * 3, [.5] * 3):
            plan = dict(shape=[64] * 3, spacing=[.25, .4, .5], origin_shift_fraction_xyz=phase)
            expected = grids.physical.make_sample(image, raw, target == 1, 'train_26', 'C01', plan, norm)
            measured = grids.probe(case, 1, plan)
            self.assertEqual(measured['target_retention'], expected['metadata']['target_retention'])
            self.assertAlmostEqual(measured['roundtrip_dice'], expected['roundtrip_dice'], places=12)

    def fixture(self, root):
        rows = []
        for alias in ('train_01', 'train_26'):
            path = root / f'{alias}.pt'
            torch.save(dict(case=alias), path)
            rows.append(dict(split='train', case=alias, path=str(path), sha256=grids.views.digest(path)))
        rows.append(dict(split='val', case='val_01', path=str(root / 'must_not_be_read.pt'), sha256='unused'))
        plans = {str(k): dict(shape=[96, 160, 208], spacing=[.25] * 3) for k in (1, 9)}
        return rows, plans

    def test_selects_train_qualified_phase_without_reading_validation(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            rows, plans = self.fixture(root)
            calls = []
            def measure(case, label, plan):
                calls.append((case['case'], label, plan['origin_shift_fraction_xyz']))
                fails = label == 1 and case['case'] == 'train_26' and plan['origin_shift_fraction_xyz'] == [0.] * 3
                return dict(target_retention=1., roundtrip_dice=.915 if fails else .97)
            selected = grids.fit(rows, plans, root / 'report.json', evaluator=measure)
            self.assertEqual(selected['1']['origin_shift_fraction_xyz'], [0., 0., .5])
            self.assertEqual(selected['9']['origin_shift_fraction_xyz'], [0.] * 3)
            self.assertFalse(any(alias.startswith('val') for alias, _, _ in calls))
            for label in ('1', '9'):
                self.assertEqual(selected[label]['shape'], plans[label]['shape'])

    def test_all_failed_candidates_stop_instead_of_lowering_gate(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            rows, plans = self.fixture(root)
            with self.assertRaisesRegex(ValueError, 'gate was not lowered'):
                grids.fit(rows, plans, root / 'report.json',
                          evaluator=lambda *a: dict(target_retention=1., roundtrip_dice=.94))

    def test_candidate_tensor_sizes_are_bounded(self):
        base = dict(shape=[96, 160, 208], spacing=[.25, .3, .5])
        candidates = list(grids.candidates(base))
        self.assertEqual(len(candidates), 24)
        self.assertTrue(all(p['shape'] == base['shape'] for p in candidates))
        self.assertTrue(all(np.all(np.asarray(p['spacing']) >= np.asarray(base['spacing']) * .6) for p in candidates))


if __name__ == '__main__':
    unittest.main()
