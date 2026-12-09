"""Training-only decisions for a bounded, matched FSDP continuation study."""
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

import sam_other_parts_data as views
import train_sam_all_parts as original

ARMS = ('control', 'hard_sampling', 'context01', 'error_loss')
FILES = ('sam_fsdp_flow_policy.py', 'train_sam_fsdp_flow.py', 'run_sam_fsdp_flow.py',
         'launch_sam_fsdp_flow.sh')


def signature():
    return {name: views.digest(Path(__file__).with_name(name)) for name in FILES}


def make_plan(quality_dir, bundle):
    original.check_cohort(bundle['rows'])
    summary = original.read(quality_dir / 'summary.json')
    contract = original.read(quality_dir / 'contract.json')
    if not summary['complete'] or summary['test_images_read'] or summary['optimizer_updates'] != 0:
        raise ValueError('A complete frozen quality audit is required')
    source = summary['results']['joint17']['train']
    if source['patients'] != 53 or not source['complete'] or source['expected_patients'] != 53:
        raise ValueError('Hard-case planning requires all53training patients')
    expected = {row['case'] for row in bundle['rows'] if row['split'] == 'train'}
    patients = [original.read(quality_dir / 'joint17' / f'{alias}.json') for alias in sorted(expected)]
    if any(p['case'] not in expected or p['split'] != 'train'
           or p['checkpoint_sha256'] != contract['checkpoints']['joint17'] for p in patients):
        raise ValueError('Training quality records differ from the frozen source')
    hard = {}
    for label in ('1', '9'):
        ranked = sorted(patients, key=lambda p: (p['sides'][label]['volume_dice'], p['case']))
        hard[label] = [p['case'] for p in ranked[:int(np.ceil(len(ranked) / 4))]]
    totals = {key: sum(p['sides'][label][key] for p in patients for label in ('1', '9'))
              for key in ('tp', 'fp', 'fn')}
    positive, negative = 1., 1.
    if totals['fp'] > 1.25 * max(1, totals['fn']):
        negative = 1.5
    elif totals['fn'] > 1.25 * max(1, totals['fp']):
        positive = 1.5
    return dict(hard_cases=hard, hard_weight=2., training_side_confusion_totals=totals,
                positive_bce_weight=positive, negative_bce_weight=negative,
                decision_source='Frozen joint17 train only; bottom quartile per side; no val/test case ranking',
                error_loss_rule='FP>1.25*FN: negative BCE1.5; FN>1.25*FP: positive BCE1.5; otherwise unchanged')


def order(entries, policy, hard, seed):
    expected = {f'train_{case:02d}' for case in range(1, 55) if case != 28}
    if any(e['case'] not in expected for e in entries):
        raise ValueError('Training sampler received a non-training case')
    rng = np.random.default_rng(seed)
    auxiliary = [i for i, e in enumerate(entries) if e['label'] not in (1, 9)]
    if not auxiliary:
        raise ValueError('Joint continuation requires auxiliary training views')
    fsdp = []
    for position, label in enumerate((1, 9)):
        pool = [i for i, e in enumerate(entries) if e['label'] == label]
        if len(pool) != 53 or {entries[i]['case'] for i in pool} != expected:
            raise ValueError('Each FSDP side must contain the53training patients exactly once')
        count = len(auxiliary) // 2 + int(len(auxiliary) % 2 and position == seed % 2)
        if count < len(pool):
            raise ValueError('Budget must cover every FSDP training view')
        weights = np.array([policy['hard_weight'] if hard and entries[i]['case'] in policy['hard_cases'][str(label)]
                            else 1. for i in pool])
        fsdp.extend(rng.permutation(pool).tolist())
        fsdp.extend(rng.choice(pool, count - len(pool), replace=True, p=weights / weights.sum()).tolist())
    return rng.permutation(auxiliary + fsdp).tolist()


class DetailLoss(torch.nn.Module):
    def __init__(self, base, dice, positive=1., negative=1.):
        super().__init__()
        self.base, self.dice = base, dice
        self.positive, self.negative, self.calls = positive, negative, 0

    def forward(self, logits, target):
        detail = self.calls % 2 == 0
        self.calls += 1
        if not detail or self.positive == self.negative == 1.:
            return self.base(logits, target)
        weights = target * self.positive + (1 - target) * self.negative
        bce = F.binary_cross_entropy_with_logits(logits, target, reduction='none')
        return self.dice(logits, target) + (bce * weights).sum() / weights.sum().clamp_min(1e-8)


def select(results, source, minimum_gain=.001, maximum_other_drop=.02):
    eligible = [(name, r) for name, r in results.items()
                if r['best_metrics']['fsdp_volume_dice'] > source['fsdp_volume_dice'] + minimum_gain
                and r['best_metrics']['other_volume_dice'] >= source['other_volume_dice'] - maximum_other_drop]
    return max(eligible, key=lambda pair: pair[1]['best_metrics']['fsdp_volume_dice'])[0] if eligible else None
