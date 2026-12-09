"""FSDP layer-depth controls, identity-initialized prior gates and native evaluation."""
import hashlib
import json
from pathlib import Path
import uuid

import numpy as np
import torch

from fsdp_research_model import ResearchModel, run_sample
import train_sam_all_parts as original
from audit_test_ground_truth import geometry_matches
from sam_parts_test_cache import atomic_json, checked_path

MODES = {'last2': (2, False), 'last4': (4, False), 'prior_gate': (2, True), 'full_encoder': (12, False)}
FILES = ('sam_fsdp_capacity.py', 'train_sam_fsdp_capacity.py', 'run_sam_fsdp_capacity.py', 'launch_sam_fsdp_capacity.sh')


def signature():
    return {name: original.views.digest(Path(__file__).with_name(name)) for name in FILES}


class CapacityModel(ResearchModel):
    def __init__(self, sam):
        super().__init__(sam)
        self.fsdp_prior = torch.nn.Parameter(torch.zeros(2))
        self.variant, self.active_label = 'history', None

    @classmethod
    def inherit(cls, source):
        result = cls(source.sam)
        result.load_state_dict({**source.state_dict(), 'fsdp_prior': torch.zeros(2)}, strict=True)
        result.amp_dtype = torch.bfloat16
        return result

    def decode(self, *args):
        refined, coarse, baseline = super().decode(*args)
        if self.active_label in (1, 9):
            gain_delta = torch.tanh(self.fsdp_prior[0 if self.active_label == 1 else 1])
            refined = refined + gain_delta * baseline
        return refined, coarse, baseline


def runner(model, sample, *args, **kwargs):
    model.active_label = sample['class_id']
    return run_sample(model, sample, *args, **kwargs)


def stage(model, mode):
    depth, gate = MODES[mode]
    model.requires_grad_(True)
    model.train()
    prefixes = ('image_encoder.', 'mask_decoder.') if depth == 12 else (
        *[f'image_encoder.blocks.{i}.' for i in range(12-depth, 12)], 'mask_decoder.')
    for name, parameter in model.sam.named_parameters():
        parameter.requires_grad_(name.startswith(prefixes))
    model.fsdp_prior.requires_grad_(gate)
    model.sam.eval()
    if depth == 12:
        model.sam.image_encoder.train()
    else:
        for index in range(12-depth, 12):
            model.sam.image_encoder.blocks[index].train()
    model.sam.mask_decoder.train()


def group_name(name):
    prefix = 'sam.image_encoder.blocks.'
    if name.startswith(prefix):
        return 'encoder_' + name[len(prefix):].split('.')[0].zfill(2)
    if name.startswith('sam.image_encoder.'):
        return 'encoder_stem_neck'
    if name.startswith('sam.mask_decoder.'):
        return 'mask_decoder'
    if name.startswith('sam.prompt_encoder.'):
        return 'prompt_encoder'
    return 'prior_gate' if name == 'fsdp_prior' else 'cnn_refiner'


class LayerAdamW(torch.optim.AdamW):
    def __init__(self, model, path, sam_lr=1e-6, cnn_lr=1e-5, gate_lr=1e-3):
        groups = {}
        for name, parameter in model.named_parameters():
            if parameter.requires_grad:
                groups.setdefault(group_name(name), []).append(parameter)
        super().__init__([dict(params=params, name=name,
            lr=gate_lr if name == 'prior_gate' else sam_lr if name.startswith('encoder_') or name == 'mask_decoder' else cnn_lr)
            for name, params in groups.items()], weight_decay=1e-4)
        self.path, self.attempt = Path(path), uuid.uuid4().hex
        self.epoch, self.update = 0, 0

    def step(self, closure=None):
        self.update += 1
        inspect = self.update == 1 or self.update % 25 == 0
        rows = []
        if inspect:
            for group in self.param_groups:
                active = [p for p in group['params'] if p.grad is not None]
                before = [p.detach().flatten()[:1024].clone() for p in active]
                norms = [p.grad.detach().float().norm() for p in active]
                rows.append((group, active, before, float(torch.stack(norms).norm()) if norms else 0.))
        result = super().step(closure)
        if inspect:
            groups = []
            for group, active, before, gradient in rows:
                delta = [p.detach().flatten()[:1024] - old for p, old in zip(active, before)]
                norm = lambda tensors: float(torch.stack([t.float().norm() for t in tensors]).norm()) if tensors else 0.
                groups.append(dict(group=group['name'], active_tensors=len(active), total_tensors=len(group['params']),
                    gradient_norm_after_clipping=gradient, sampled_weight_update_norm=norm(delta),
                    sampled_relative_update=norm(delta) / max(norm(before), 1e-12), sample_elements_per_tensor=1024))
            parameter = self.param_groups[0]['params'][0]
            item = dict(epoch=self.epoch, update=self.update, attempt=self.attempt, groups=groups,
                        cuda_peak_mib=torch.cuda.max_memory_allocated(parameter.device)/2**20 if parameter.is_cuda else None)
            with self.path.open('a') as stream:
                stream.write(json.dumps(item) + '\n')
        return result


def fingerprint(model):
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def evaluate(model, bundle, cache, device, split='val', export=None, token=None, surface_function=None):
    if surface_function is None:
        from fsdp_research_metrics import surface_metrics
        surface_function = surface_metrics
    original.check_cohort(bundle['rows'])
    expected = 53 if split == 'train' else 10 if split == 'val' else 0
    if not expected:
        raise ValueError('Capacity evaluation permits train/validation only')
    if export is not None:
        export.mkdir(parents=True, exist_ok=True)
        token = token or fingerprint(model)
    patients, retention = [], []
    model.eval()
    for row in (row for row in bundle['rows'] if row['split'] == split):
        if original.views.digest(row['path']) != row['sha256']:
            raise ValueError('Native evaluation cache changed')
        case = torch.load(row['path'], map_location='cpu', weights_only=False)
        if case['case'] != row['case']:
            raise ValueError('Native evaluation case alias differs')
        entries = [e for e in bundle['entries'][split] if e['case'] == row['case']]
        expected_labels = {int(k) for k, count in row['counts'].items() if count > 0}
        if {e['label'] for e in entries} != expected_labels or len(entries) != len(expected_labels):
            raise ValueError('Cached present-class coverage differs')
        marker = export / f'{row["case"]}.metrics.json' if export is not None else None
        mask_path = export / f'{row["case"]}_prediction17.nii.gz' if export is not None else None
        if marker is not None and marker.exists():
            record = original.read(marker)
            if (record['token'] != token or record['native_sha256'] != row['sha256']
                    or record['patient']['case'] != row['case']
                    or original.views.digest(mask_path) != record['mask_sha256']):
                raise ValueError('Completed capacity evaluation identity changed')
            image = original.physical.sitk.ReadImage(str(mask_path))
            if not geometry_matches(image, original.physical.image_xyz(case['native_target'],case['native'])):
                raise ValueError('Completed prediction geometry differs')
            prediction = original.physical.xyz(image)
            if not np.isin(prediction,range(18)).all():
                raise ValueError('Completed prediction contains unknown class IDs')
            actual = original.score_case(case,prediction,bundle['mapping'],lambda *args:{})
            cached = record['patient']
            if (any(actual[k] != cached[k] for k in ('case','other_volume_dice','all17_volume_dice'))
                    or any(value != cached['fsdp'][key] for key,value in actual['fsdp'].items())
                    or len(actual['classes']) != len(cached['classes'])
                    or any(any(value != previous[key] for key,value in current.items())
                           for current,previous in zip(actual['classes'],cached['classes']))):
                raise ValueError('Completed capacity evaluation metrics changed')
            patient = record['patient']
            print(f'{split}/{row["case"]}: verified native prediction reused', flush=True)
        else:
            prediction = np.zeros(case['native_target'].shape, np.uint8)
            best = np.zeros(prediction.shape, np.float32)
            for entry in entries:
                sample = torch.load(checked_path(cache, entry), map_location='cpu', weights_only=False)
                if sample['case'] != row['case'] or sample['class_id'] != entry['label']:
                    raise ValueError('Native evaluation sample identity differs')
                seed = 2026 + int(row['case'].split('_')[-1])*100 + entry['label']
                with torch.inference_mode():
                    _, outputs = runner(model, sample, device, seed)
                native = original.physical.restore_logits(outputs[5]['refined'][0,0].float().cpu().numpy(),sample)
                full = original.physical.xyz(original.physical.resample(original.physical.image_xyz(native,sample['native']),
                    case['native'],original.physical.sitk.sitkLinear,-30.))
                if not np.isfinite(full).all():
                    raise ValueError('Nonfinite native logits')
                take = full > best
                prediction[take], best[take] = entry['label'],full[take]
                del sample, outputs, native, full, take
            patient = original.score_case(case,prediction,bundle['mapping'],surface_function)
            if export is not None:
                temporary = export / f'{row["case"]}_prediction17.tmp.nii.gz'
                original.physical.sitk.WriteImage(original.physical.image_xyz(prediction,case['native']),str(temporary),True)
                temporary.replace(mask_path)
                atomic_json(marker,dict(token=token,native_sha256=row['sha256'],mask_sha256=original.views.digest(mask_path),patient=patient))
        patients.append(patient)
        retention.extend(dict(case=row['case'],label=e['label'],target_retention=e['target_retention']) for e in entries)
        print(f'{split}/{row["case"]}: native FSDP Dice={patient["fsdp"]["volume_dice"]:.2%}',flush=True)
        del case,prediction
    if len(patients) != expected:
        raise ValueError('Capacity evaluation cohort incomplete')
    result = dict(patients=patients,roi_coverage=retention,
        fsdp_volume_dice=float(np.mean([p['fsdp']['volume_dice'] for p in patients])),
        fsdp_surface_dice_1mm=float(np.mean([p['fsdp'].get('surface_dice_1mm',0.) for p in patients])),
        other_volume_dice=float(np.mean([p['other_volume_dice'] for p in patients])),
        all17_volume_dice=float(np.mean([p['all17_volume_dice'] for p in patients])))
    for label in (1,9):
        result[bundle['mapping'][str(label)]+'_volume_dice'] = float(np.mean([
            r['volume_dice'] for p in patients for r in p['classes'] if r['label']==label]))
    return result
