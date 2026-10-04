"""Frozen paired perception diagnostic v3.

Usage: python -m mirrorframe.paired_diagnostic --validate or --split smoke/dev
--group A/B/C/D --model PATH. Reads accepted pairs and original images; writes
new immutable run directories with independent raw predictions and provenance.
Gold and review metadata never enter the model input allowlist.
"""
import argparse
import json
import math
import socket
import time
import re
import uuid
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

from .io import read_jsonl, safe_image, sha256, write_json
from .model import HFPolicy
from .provenance import snapshot
from .model_paths import resolve_model_path, model_files_present

DATA = Path('data/annotations/assisted_reviewed_v1/pairs.jsonl')
IMAGES = Path('data/mirrorqa_dedup_v1/images')
CONFIG = dict(protocol='paired_perception_v3', adapter=None, do_sample=False,
              enable_thinking=False, max_pixels=262144, max_new_tokens=64,
              seed=20260920, evidence_verified=False)
INSTRUCTION = ('Answer the current question using the original image and any supplied observations. '
               'Body side means the subject\'s anatomical side; image side means image coordinates. '
               'Coordinates are original-image pixels; boxes are [x_min,y_min,x_max,y_max]. '
               'Return only a JSON object with exactly one field semantic_answer, '
               'whose value is left, right, or unknown. Use unknown if evidence is insufficient. '
               'Do not use Markdown, backticks, code fences, explanations, or thinking text. '
               'Your response must start with { and end with }.\n')


def anchors(row):
    # Read only the current question; never consult its paired question/review.
    question = row['question']
    target = question.split('属于')[0].rsplit('的', 1)[-1]
    if '双肩' in question or ('属于' in question and '手' in target):
        joint = 'shoulder'
    elif '双髋' in question or ('属于' in question and any(s in target for s in ('鞋', '脚', '腿', '靴'))):
        joint = 'hip'
    else:
        raise ValueError('current question has no recognized shoulder/hip anchor family')
    points = [row['keypoints'][f'{side}_{joint}'] for side in ('left', 'right')]
    if any(p is None or len(p) != 2 for p in points):
        raise ValueError('missing anchor')
    return sorted(points, key=lambda p: (p[0], p[1]))


def model_input(row, group):
    if group not in 'ABCD' or len(group) != 1:
        raise ValueError('invalid group')
    observations = {}
    if group in 'BCD':
        observations['target_box'] = row['target_box']
    if group in 'CD':
        observations['subject_box'] = row['owner_box']
    if group == 'D':
        observations['anonymous_anchors'] = anchors(row)
    return {'question': row['question'], 'observations': observations}


def prompt(payload):
    return INSTRUCTION + json.dumps(payload, ensure_ascii=False, allow_nan=False)


def parse(text):
    try:
        def no_duplicate_keys(pairs):
            result = {}
            for key, item in pairs:
                if key in result:
                    raise ValueError('duplicate JSON key')
                result[key] = item
            return result
        value = json.loads(text, object_pairs_hook=no_duplicate_keys)
        if not isinstance(value, dict) or set(value) != {'semantic_answer'}:
            raise ValueError('expected exactly semantic_answer')
        if value['semantic_answer'] not in ('left', 'right', 'unknown'):
            raise ValueError('invalid semantic answer')
        return value['semantic_answer'], None
    except (ValueError, TypeError) as exc:
        return None, f'invalid_response: {exc}'


def validate(rows):
    from PIL import Image
    manifest = json.loads(DATA.with_name('manifest.json').read_text())
    if sha256(DATA) != manifest['artifact_sha256'][str(DATA)]:
        raise ValueError('accepted data hash mismatch')
    ids, pairs, sources = set(), defaultdict(list), defaultdict(set)
    sizes = {}
    for row in rows:
        if row['sample_id'] in ids:
            raise ValueError('duplicate sample')
        ids.add(row['sample_id'])
        pairs[row['pair_id']].append(row)
        sources[row['source_group']].add(row['split'])
        if row['image'] not in sizes:
            with Image.open(safe_image(IMAGES, row['image'])) as image:
                sizes[row['image']] = image.size
                image.verify()
        width, height = sizes[row['image']]
        for box in (row['target_box'], row['owner_box']):
            if len(box) != 4 or not all(math.isfinite(x) for x in box):
                raise ValueError('invalid box')
            if not (0 <= box[0] < box[2] <= width and 0 <= box[1] < box[3] <= height):
                raise ValueError('box outside original image')
        for x, y in anchors(row):
            if not (math.isfinite(x) and math.isfinite(y) and 0 <= x <= width and 0 <= y <= height):
                raise ValueError('anchor outside image')
        if row['evidence_verified'] is not False:
            raise ValueError('unexpected evidence provenance')
        if row['semantic_answer'] not in ('left', 'right'):
            raise ValueError('invalid gold')
    for members in pairs.values():
        if len(members) != 2 or {r['frame'] for r in members} != {'body', 'screen'}:
            raise ValueError('incomplete pair')
        for key in ('image', 'split', 'source_group', 'target_box', 'owner_box', 'keypoints'):
            if members[0][key] != members[1][key]:
                raise ValueError('inconsistent pair')
    if any(len(s) != 1 for s in sources.values()):
        raise ValueError('source split overlap')
    counts = Counter(row['split'] for row in rows)
    if counts != {'train': 120, 'dev': 64} or len(pairs) != 92:
        raise ValueError('unexpected accepted split')
    return dict(questions=len(rows), pairs=len(pairs), counts=dict(counts),
                images=len(sizes), data_sha256=sha256(DATA), source_independence_proven=False)


def select(rows, split):
    if split == 'dev':
        return sorted((r for r in rows if r['split'] == 'dev'), key=lambda r: r['sample_id'])
    pair_ids = sorted({r['pair_id'] for r in rows if r['split'] == 'train'})[:2]
    return sorted((r for r in rows if r['pair_id'] in pair_ids), key=lambda r: r['sample_id'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--validate', action='store_true')
    parser.add_argument('--split', choices=['smoke', 'dev'])
    parser.add_argument('--group', choices=list('ABCD'))
    parser.add_argument('--model')
    parser.add_argument('--smoke-runs', nargs=4, help='A/B/C/D completed smoke directories; required for dev')
    args = parser.parse_args()
    rows = read_jsonl(DATA)
    if args.validate:
        print(json.dumps(validate(rows), indent=2))
        return
    if not all((args.split, args.group, args.model)):
        parser.error('split, group, model required')
    args.model = str(resolve_model_path(args.model).resolve())
    if not model_files_present(args.model):
        raise ValueError('model snapshot is incomplete')
    frozen = json.loads(Path('artifacts/paired_diagnostic_v3/protocol.json').read_text())
    if any(frozen.get(k) != v for k, v in CONFIG.items()) or frozen['instruction'] != INSTRUCTION:
        raise ValueError('runner differs from frozen protocol; register a new version')
    if frozen['data_sha256'] != sha256(DATA):
        raise ValueError('data differs from frozen protocol')
    if args.split == 'dev':
        if not args.smoke_runs:
            parser.error('dev requires four completed --smoke-runs')
        expected = {r['sample_id'] for r in select(rows, 'smoke')}
        for group, directory in zip('ABCD', args.smoke_runs):
            directory = Path(directory)
            config = json.loads((directory / 'config.json').read_text())
            status = json.loads((directory / 'status.json').read_text())
            predictions = read_jsonl(directory / 'predictions.jsonl')
            if (config['group'] != group or config['split'] != 'smoke' or
                config['model'] != str(Path(args.model).resolve()) or
                config['instruction'] != INSTRUCTION or config['data_sha256'] != sha256(DATA) or
                any(config.get(k) != v for k, v in CONFIG.items()) or
                status != {'status': 'complete', 'records': 4} or
                len(predictions) != 4 or {p['sample_id'] for p in predictions} != expected or
                any(p.get('reason') or parse(p.get('raw', {}).get('text', ''))[1] for p in predictions)):
                raise ValueError('smoke is incomplete or incompatible')
            source_hashes = {p.name: sha256(p) for p in Path(__file__).parent.glob('*.py')}
            if config['provenance']['source_sha256'] != source_hashes:
                raise ValueError('source changed since smoke; run new smoke')
            if config.get('model_download') != json.loads((Path(args.model) / '.spatialframe-download.json').read_text()):
                raise ValueError('model snapshot changed since smoke')
    import torch
    torch.manual_seed(CONFIG['seed'])
    selected = select(rows, args.split)
    run_id = time.strftime('%Y%m%dT%H%M%SZ', time.gmtime()) + '_' + re.sub(r'[^a-zA-Z0-9_-]', '-', socket.gethostname()) + '_' + args.split + '_' + args.group + '_' + uuid.uuid4().hex[:8]
    output = Path('artifacts/runs') / run_id
    output.mkdir(parents=True, exist_ok=False)
    metadata = dict(CONFIG, group=args.group, split=args.split, run_id=run_id,
                    data_sha256=sha256(DATA), model=str(Path(args.model).resolve()),
                    sample_ids=[r['sample_id'] for r in selected], instruction=INSTRUCTION,
                    image_sha256={r['image']: sha256(safe_image(IMAGES, r['image'])) for r in selected},
                    provenance=snapshot(output, args.model))
    metadata['git_commit'] = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
    metadata['protocol_sha256'] = sha256(Path('artifacts/paired_diagnostic_v3/protocol.json'))
    metadata['prompt_sha256'] = __import__('hashlib').sha256(INSTRUCTION.encode()).hexdigest()
    metadata['gpu'] = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid,name,memory.used,utilization.gpu', '--format=csv'], text=True)
    download = Path(args.model) / '.spatialframe-download.json'
    if download.exists():
        metadata['model_download'] = json.loads(download.read_text())
    write_json(output / 'config.json', metadata)
    write_json(output / 'status.json', dict(status='loading', records=0))
    try:
        policy = HFPolicy(args.model, max_new_tokens=64, max_pixels=262144)
    except Exception as exc:
        write_json(output / 'status.json', dict(status='load_failed', records=0, error=repr(exc)))
        raise
    with (output / 'predictions.jsonl').open('x') as handle:
        for row in selected:
            payload = model_input(row, args.group)
            record = dict(sample_id=row['sample_id'], model_input=payload)
            torch.cuda.reset_peak_memory_stats()
            started = time.perf_counter()
            try:
                raw = policy.generate([safe_image(IMAGES, row['image'])], prompt(payload))
                answer, reason = parse(raw['text'])
                record.update(raw=raw, semantic_answer=answer, reason=reason)
            except Exception as exc:
                record.update(semantic_answer=None, reason=f'inference_failure: {type(exc).__name__}: {exc}',
                              raw=dict(elapsed_seconds=time.perf_counter()-started,
                                       peak_gpu_bytes=torch.cuda.max_memory_allocated()))
            handle.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n')
            handle.flush()
            print(row['sample_id'], record['semantic_answer'], record['reason'], flush=True)
            if (record.get('reason') or '').startswith('inference_failure: OutOfMemoryError'):
                write_json(output / 'status.json', dict(status='interrupted_oom', error=record['reason']))
                raise RuntimeError('OOM: preserve partial run and use a new run ID after resolving resources')
    write_json(output / 'status.json', dict(status='complete', records=len(selected)))
    print(output)


if __name__ == '__main__':
    main()
