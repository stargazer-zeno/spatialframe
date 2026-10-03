"""Separate accepted evidence from local resources.

Usage: scripts/check_readiness.py calls check(root, model). Reads accepted manifests
and local model/GPU status; returns a report without writing files.
"""
import json
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

from .annotations import index_unique
from .assisted import validate_review
from .io import read_jsonl, safe_image, sha256
from .model_paths import resolve_model_path, model_files_present

ACCEPTED = Path('data/annotations/assisted_reviewed_v1')
PACKET = Path('data/annotations/assisted_pilot_v1/review_packet.jsonl')


def accepted_data(root):
    root = Path(root)
    errors = []
    try:
        manifest = json.loads((root / ACCEPTED / 'manifest.json').read_text())
        required = {str(ACCEPTED / name) for name in ('pairs.jsonl', 'review_report.json', 'pairs.jsonl.report.json')}
        if set(manifest['artifact_sha256']) != required:
            raise ValueError('accepted artifact hash manifest incomplete')
        for relative, digest in manifest['artifact_sha256'].items():
            path = (root / relative).resolve()
            if not path.is_relative_to(root.resolve()) or sha256(path) != digest:
                raise ValueError('artifact hash mismatch: ' + relative)
        if sha256(root / PACKET) != manifest['packet_sha256']:
            raise ValueError('packet hash mismatch')
        report = json.loads((root / ACCEPTED / 'review_report.json').read_text())
        items = index_unique(report['items'])
        packet = index_unique(read_jsonl(root / PACKET))
        if (set(items) != set(packet) or len(items) != 120 or
                report['human_reviewed_valid'] != 120 or any(x['errors'] for x in items.values())):
            raise ValueError('accepted review report incomplete')
        rows = read_jsonl(root / ACCEPTED / 'pairs.jsonl')
        index_unique(rows)
        groups, pairs = defaultdict(set), defaultdict(list)
        for row in rows:
            if (row['protocol'] != 'assisted_single_human_v1' or row['evidence_verified'] is not False
                    or row['label_origin'] != 'machine_assisted_human_reviewed'):
                raise ValueError('invalid assisted provenance')
            if row['semantic_answer'] not in ('left', 'right'):
                raise ValueError('invalid answer')
            groups[row['source_group']].add(row['split'])
            pairs[row['pair_id']].append(row)
            safe_image(root / 'data/mirrorqa_dedup_v1/images', row['image'])
        if any(len(splits) != 1 for splits in groups.values()):
            raise ValueError('source group crosses train/dev')
        for sid, members in pairs.items():
            if (sid not in items or len(members) != 2 or {r['frame'] for r in members} != {'body', 'screen'}
                    or any(len({r[k] for r in members}) != 1 for k in ('source_group', 'split', 'image'))):
                raise ValueError('invalid pair: ' + sid)
        counts = dict(Counter(r['split'] for r in rows))
        if len(pairs) != 92 or counts != {'train': 120, 'dev': 64} or counts != manifest['question_counts_by_split']:
            raise ValueError('accepted pilot counts changed')
        return {'valid': True, 'pairs': len(pairs), 'question_counts_by_split': counts,
                'independent_evidence': False, 'errors': []}
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        errors.append(str(exc))
    return {'valid': False, 'errors': errors, 'independent_evidence': False}


def gpu_status():
    try:
        result = subprocess.run(['nvidia-smi', '--query-gpu=index,memory.free,utilization.gpu',
                                 '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=10, check=True)
        devices = []
        for line in result.stdout.splitlines():
            index, free, utilization = [int(x.strip()) for x in line.split(',')]
            devices.append({'index': index, 'free_mib': free, 'utilization_percent': utilization})
        return {'available': True, 'devices': devices,
                'candidate_indices': [d['index'] for d in devices if d['free_mib'] >= 24000 and d['utilization_percent'] <= 5],
                'note': 'Conservative scheduling screen only; not a reservation or a tested minimum VRAM requirement.'}
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        return {'available': False, 'devices': [], 'candidate_indices': [], 'error': str(exc)}


def check(root='.', model=None, gpu=None):
    root = Path(root)
    accepted = accepted_data(root)
    raw = {'available': False, 'valid': False, 'note': 'Optional for using accepted pairs; required to repeat full submission validation.'}
    try:
        manifest = json.loads((root / ACCEPTED / 'manifest.json').read_text())
        path = root / manifest['raw_submission_archive']
        raw['available'] = path.is_file()
        if raw['available']:
            if sha256(path) != manifest['submission_sha256']:
                raise ValueError('raw submission hash mismatch')
            base = index_unique(read_jsonl(root / PACKET))
            rows = index_unique(read_jsonl(path))
            raw['valid'] = set(base) == set(rows) and all(not validate_review(r, base[sid]) for sid, r in rows.items())
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        raw['error'] = str(exc)
    model_path = resolve_model_path(model)
    if not model_path.is_absolute():
        model_path = root / model_path
    model_files = model_files_present(model_path)
    gpu = gpu_status() if gpu is None else gpu
    pending = []
    if not accepted['valid']: pending.append('Repair or restore accepted diagnostic data; see errors.')
    if not model_files: pending.append('Provide --model with a local model directory containing config and weights.')
    if not gpu['candidate_indices']: pending.append('No idle GPU candidate; continue CPU work and recheck before inference.')
    return {'active_protocol': 'assisted_single_human_v1',
            'historical_completion': {'source': 'docs/progress.md', 'p0_recorded_complete': True,
                                      'assisted_review_recorded_complete': True,
                                      'note': 'Historical record, not a claim that old run files exist locally.'},
            'accepted_diagnostic_data': accepted, 'raw_submission_revalidation': raw,
            'local_resources': {'model_path': str(model_path) if model_path else None,
                                'model_files_present': model_files, 'gpu': gpu,
                                'old_p0_runs_present': all((root / p).is_file() for p in (
                                    'artifacts/runs/p0_lora_smoke/training.json',
                                    'artifacts/runs/p0_adapter_reload/predictions.jsonl'))},
            'cpu_diagnostic_preparation_ready': accepted['valid'],
            'inference_resource_candidate_ready': accepted['valid'] and model_files and bool(gpu['candidate_indices']),
            'note': 'Model loading, CUDA compatibility and the new paired diagnostic runner still require smoke validation.',
            'formal_evidence_training_ready': False, 'final_ready': False, 'pending_inputs': pending}
