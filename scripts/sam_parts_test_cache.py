"""Stage frozen test CT/GT and class views on CPU before GPU evaluation."""
import fcntl
import json
from pathlib import Path
import shutil

import numpy as np
import torch

import physical_fsdp as physical
import sam_other_parts_data as views


def read(path):
    return json.loads(Path(path).read_text())


def atomic_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    physical.save(temporary, value)
    temporary.replace(path)


def contract(config, summary, proof, allow_partial_fov=False):
    return dict(schema=2, allow_partial_fov=allow_partial_fov, checkpoint_sha256=summary['checkpoint_sha256'],
                manifest_sha256=proof['manifest_sha256'], audit_sha256=config['audit_sha256'],
                labels=list(views.LABELS), mapping=config['mapping'], plans=proof['plans'],
                normalization=proof['normalization'],
                preprocessing_sha256={name: views.digest(Path(__file__).with_name(name)) for name in
                    ('sam_parts_test_cache.py', 'evaluate_sam_parts_test.py',
                     'sam_other_parts_data.py', 'physical_fsdp.py')})


def storage_bytes(value):
    if torch.is_tensor(value):
        if value.device.type != 'cpu':
            raise ValueError('Test caches must contain CPU tensors only')
        return value.untyped_storage().nbytes()
    if isinstance(value, np.ndarray):
        return value.nbytes
    if isinstance(value, dict):
        return sum(storage_bytes(v) for v in value.values())
    if isinstance(value, (tuple, list)):
        return sum(storage_bytes(v) for v in value)
    return 0


def save_tensor(root, relative, value):
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    required = int(storage_bytes(value) * 1.1) + 2**20 + 12 * 2**30
    if shutil.disk_usage(root).free < required:
        raise ValueError('Insufficient cache disk space; retaining at least12GiBfor evaluation exports')
    temporary = path.with_suffix('.pt.tmp')
    torch.save(value, temporary)
    temporary.replace(path)
    return dict(file=relative, sha256=views.digest(path))


def checked_path(root, entry, verify=True):
    root = Path(root).resolve()
    path = (root / entry['file']).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError('Missing cache file or path outside cache directory')
    if verify and views.digest(path) != entry['sha256']:
        raise ValueError('Test cache checksum changed: ' + entry['file'])
    return path


def validate_patient(root, patient, source, verify=True):
    if patient['case'] != source['case']:
        raise ValueError('Test cache patient order differs')
    expected = [label for label in views.LABELS if source['class_voxels'][str(label)] > 0]
    if [row['label'] for row in patient['views']] != expected:
        raise ValueError('Test cache class coverage differs')
    for entry in (patient['native'], *patient['views']):
        checked_path(root, entry, verify)


def validate_cache(root, expected_contract, records, verify=True):
    root = Path(root).resolve()
    manifest = read(root / 'prepared.json')
    aliases = [f'test_{i:02d}' for i in range(1, len(records) + 1)]
    if (not manifest['complete'] or manifest['split'] != 'test' or not manifest['test_images_read']
            or manifest['contract'] != expected_contract
            or manifest['gpu_used'] or manifest['optimizer_updates'] != 0
            or [p['case'] for p in manifest['patients']] != aliases
            or [p['case'] for p in manifest['inputs']] != aliases):
        raise ValueError('Incomplete test cache or frozen cache contract/cohort differs')
    for patient, source in zip(manifest['patients'], manifest['inputs']):
        validate_patient(root, patient, source, verify)
    return manifest


def load_native(root, patient):
    case = torch.load(checked_path(root, patient['native']), map_location='cpu', weights_only=False)
    if case['case'] != patient['case']:
        raise ValueError('Native cache patient identity differs')
    return physical.image_xyz(case['raw_native'], case['native']), case


def load_sample(root, patient, label):
    entry = next(row for row in patient['views'] if row['label'] == label)
    sample = torch.load(checked_path(root, entry), map_location='cpu', weights_only=False)
    if sample['case'] != patient['case'] or sample['class_id'] != label:
        raise ValueError('Cached class view identity differs')
    return sample


def prepare(args):
    from evaluate_sam_parts_test import frozen_inputs, inspect_inputs, load_case, check_view_coverage
    torch.set_num_threads(args.cpu_threads)
    physical.sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(args.cpu_threads)
    config, summary, proof, _, records = frozen_inputs(args)
    root = args.output.expanduser().resolve()
    for protected in (args.run_dir.resolve(), args.source_root.resolve(),
                      Path(proof['prepared_path']).resolve().parent.parent):
        if root == protected or root.is_relative_to(protected):
            raise ValueError('Cache must be separate from datasets and trained source runs')
    identity = contract(config, summary, proof, getattr(args, 'allow_partial_fov', False))
    root.mkdir(parents=True, exist_ok=True)
    with (root / 'prepare.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError('Another preparation process is using this test cache') from None
        if (root / 'prepared.json').exists():
            result = validate_cache(root, identity, records)
            print(f'CPU test cache verified: {len(result["patients"])} patients; {root}', flush=True)
            return result
        if (root / 'contract.json').exists():
            if not args.resume or read(root / 'contract.json') != identity:
                raise ValueError('Use --resume with the same frozen contract, or choose a new cache directory')
        else:
            if any(path.name != 'prepare.lock' for path in root.iterdir()):
                raise ValueError('Cache directory is not empty and has no recognized contract')
            atomic_json(root / 'contract.json', identity)
        if (root / 'inputs.json').exists():
            inputs = read(root / 'inputs.json')
        else:
            inputs = inspect_inputs(args, records, config['mapping'])
            atomic_json(root / 'inputs.json', inputs)
        if [r['case'] for r in inputs] != [f'test_{i:02d}' for i in range(1, len(records) + 1)]:
            raise ValueError('Prepared input cohort differs from frozen test membership')
        patients = []
        for record, source in zip(records, inputs):
            alias = source['case']
            completed = root / f'{alias}.json'
            if completed.exists():
                patient = read(completed)
                validate_patient(root, patient, source)
            else:
                for key, path in source['paths'].items():
                    if views.digest(path) != source['sha256'][key]:
                        raise ValueError(f'{alias}: original input changed after preflight')
                image, case = load_case(record, alias, source['paths'])
                native = save_tensor(root, f'native/{alias}.pt', case)
                staged = []
                for label in views.LABELS:
                    if not source['class_voxels'][str(label)]:
                        continue
                    atomic_json(root / 'progress.json', dict(complete=False, stage='preparing_class',
                        case=alias, label=label, patients_completed=len(patients), gpu_used=False, optimizer_updates=0))
                    sample = views.make_view(case, label, proof['plans'][str(label)], proof['normalization'])
                    coverage = check_view_coverage(sample, getattr(args, 'allow_partial_fov', False))
                    if coverage and coverage['target_voxels_outside_detail_field']:
                        print('Partial frozen ROI; full native GT retained for scoring: ' + json.dumps(coverage), flush=True)
                    sample.pop('raw_native', None)
                    entry = save_tensor(root, f'samples/{alias}_C{label:02d}.pt', sample)
                    staged.append(dict(label=label, coverage=coverage, **entry))
                    print(f'CPU cache: {alias}/class{label} saved', flush=True)
                    del sample
                patient = dict(case=alias, native=native, views=staged)
                atomic_json(completed, patient)
                del image, case
            patients.append(patient)
            atomic_json(root / 'progress.json', dict(complete=False, stage='patient_cached',
                        patients_completed=len(patients), expected_patients=len(records), gpu_used=False, optimizer_updates=0))
        result = dict(complete=True, split='test', test_images_read=True, gpu_used=False, optimizer_updates=0,
                      contract=identity, inputs=inputs, patients=patients)
        atomic_json(root / 'prepared.json', result)
        atomic_json(root / 'progress.json', dict(complete=True, patients_completed=len(patients),
                                               gpu_used=False, optimizer_updates=0))
        print(f'CPU test cache complete: {len(patients)} patients; {root}', flush=True)
        return result
