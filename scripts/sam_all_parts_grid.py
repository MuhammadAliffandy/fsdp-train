"""Fit FSDP input grids against training-only native-label roundtrip fidelity."""
import itertools
import numpy as np
import torch

import physical_fsdp as physical
import sam_other_parts_data as views
from sam_parts_test_cache import atomic_json


def probe(case, label, plan):
    mask = np.asarray(case['native_target']) == label
    source = case['native']
    low, high = physical.world_bounds(mask, source)
    shape, spacing = np.asarray(plan['shape']), np.asarray(plan['spacing'])
    phase = np.asarray(plan.get('origin_shift_fraction_xyz', [0., 0., 0.]))
    grid = dict(size=shape.tolist(), spacing=spacing.tolist(),
                origin=((low + high) / 2 - (shape - 1) * spacing / 2 + phase * spacing).tolist(),
                direction=np.eye(3).ravel().tolist())
    image = physical.image_xyz(mask.astype(np.uint8), source)
    target = physical.xyz(physical.resample(image, grid, physical.sitk.sitkNearestNeighbor,
                                           pixel=physical.sitk.sitkUInt8)).astype(bool)
    if not target.any():
        return dict(target_retention=0., roundtrip_dice=0.)
    ones = physical.sitk.Image(image.GetSize(), physical.sitk.sitkUInt8) + 1
    ones.CopyInformation(image)
    valid = physical.xyz(physical.resample(ones, grid, physical.sitk.sitkNearestNeighbor,
                                          pixel=physical.sitk.sitkUInt8)).astype(bool)
    native, selection, _ = physical.native_reference(grid, source, mask)
    points = physical.world_points(np.argwhere(mask), source)
    lower = np.asarray(grid['origin']) - spacing / 2
    upper = np.asarray(grid['origin']) + (shape - .5) * spacing
    retained = float(np.all((points >= lower - 1e-6) & (points <= upper + 1e-6), axis=1).mean())
    sample = dict(grid=grid, native=native, valid=torch.from_numpy(valid)[None, None])
    restored = physical.restore_logits(target.astype(np.float32) * 2 - 1, sample) > 0
    truth = mask[selection]
    if int(truth.sum()) != int(mask.sum()):
        raise ValueError('Grid probe lost native scoring GT')
    dice = 2 * int((restored & truth).sum()) / (int(restored.sum()) + int(mask.sum()))
    return dict(target_retention=retained, roundtrip_dice=dice)


def candidates(base):
    for scale in (1., .8, .6):
        for phase in itertools.product((0., .5), repeat=3):
            yield dict(shape=list(base['shape']), spacing=(np.asarray(base['spacing']) * scale).tolist(),
                       origin_shift_fraction_xyz=list(phase))


def fit(rows, base_plans, report_path, evaluator=probe):
    training = [row for row in rows if row['split'] == 'train']
    if not training or any(not r['case'].startswith('train_') or r['case'] == 'train_28' for r in training):
        raise ValueError('Only valid training cases can fit FSDP grids')
    selected, report = {}, dict(derived_from='training native GT only; no validation/test fitting', labels={})
    for label in (1, 9):
        ordered = list(training)
        trials = []
        report['labels'][str(label)] = trials
        for plan in candidates(base_plans[str(label)]):
            trial = dict(plan=plan, passed=False, checked_cases=0, minimum_roundtrip=1., minimum_retention=1.)
            for row in ordered:
                if views.digest(row['path']) != row['sha256']:
                    raise ValueError('Training native cache changed during grid fitting')
                case = torch.load(row['path'], map_location='cpu', weights_only=False)
                measured = evaluator(case, label, plan)
                del case
                if not np.isfinite([measured['roundtrip_dice'], measured['target_retention']]).all():
                    raise ValueError('Nonfinite train-only grid measurement')
                trial['checked_cases'] += 1
                trial['minimum_roundtrip'] = min(trial['minimum_roundtrip'], measured['roundtrip_dice'])
                trial['minimum_retention'] = min(trial['minimum_retention'], measured['target_retention'])
                if measured['roundtrip_dice'] < .95 or measured['target_retention'] < 1 - 1e-6:
                    trial['failed_case'] = row['case']
                    ordered = [row] + [other for other in ordered if other['case'] != row['case']]
                    break
            else:
                trial['passed'] = True
                selected[str(label)] = plan
            trials.append(trial)
            atomic_json(report_path, report)
            print(f'Train grid class{label}: phase={plan["origin_shift_fraction_xyz"]}; '
                  f'roundtrip_min={trial["minimum_roundtrip"]:.4f}; '
                  f'checked={trial["checked_cases"]}; passed={trial["passed"]}', flush=True)
            if trial['passed']:
                break
        if str(label) not in selected:
            raise ValueError(f'No bounded train-only grid passes retention1/roundtrip0.95 for class{label}; '
                             f'inspect {report_path}; gate was not lowered')
    return selected
