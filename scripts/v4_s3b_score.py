"""Score a sealed, complete SymPL benchmark and same-scene analytic diagnostic.

Usage: S3A_RUN BENCHMARK_OUTPUT. Verify the entire real-image population and
input hashes before reading gold. Preserve failures, latency, native and
train-disjoint denominators. A CPU example cannot be scored as a benchmark.
"""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

from v4_s3_assets import sha
from v4_s3_layout import analytic
from v4_s3_population import checked, write
from v4_s3_replay import SCOPE_SHA, inputs, parse
from v4_s3_score import paired
from v4_s3_visual import SNAPSHOT
from v4_s3b_runtime import DINO_PIN


def normalize(name):
    return ' '.join(name.lower().replace('’', '').replace("'", '').split()).removeprefix('the ')


def interpret(category, targets, answer):
    if not answer or answer.lower().startswith('fail'):
        return None
    if category == 'left_right':
        return {'Left': 0, 'Right': 1}.get(answer)
    if category == 'visibility':
        return {'Yes, Visible': 0, 'Not': 1}.get(answer)
    if category != 'facing':
        raise ValueError('unsupported relation')
    names = [normalize(n) for n in targets]
    match = normalize(answer)
    return names.index(match) if names.count(match) == 1 else None


def geometric_answer(trace):
    """Read only the model's estimated scene, reference and predicted category."""
    scene = trace.get('scene')
    ref = trace.get('viewer')
    category = trace.get('category')
    if not scene or ref not in scene or category not in ('left_right', 'visibility', 'facing'):
        return None
    # JSON keys may be sorted. Use object order from the extractor.
    names = list(dict.fromkeys(n for n in trace['names'] if n not in (ref, 'camera', 'top_view')))
    if len(names) != (2 if category == 'facing' else 1) or any(n not in scene for n in names):
        return None
    points = np.asarray([scene[n]['position'] for n in [ref, *names]], dtype=float)
    forward = np.asarray(scene[ref]['orientation'], dtype=float)
    if (forward.shape != (3,) or not np.isfinite(forward).all() or not np.isfinite(points).all()
            or np.hypot(forward[0], forward[2]) < 1e-10):
        return None
    answer = analytic(category, points, forward)
    if answer is None:
        return None
    labels = {'left_right': ('Left', 'Right'), 'visibility': ('Yes, Visible', 'Not'), 'facing': names}
    return labels[category][answer]


def read_traces(dest, index, prompts):
    seal = json.loads((dest/'seal.json').read_bytes())
    if not (seal['scope'] == SCOPE_SHA and seal['device'] == 'cuda:0' and seal['gpuq']
            and seal['qwen'] == SNAPSHOT and seal['dinov2'] == DINO_PIN
            and seal['n'] == len(prompts) == 1039):
        raise ValueError('not a full benchmark')
    for script in ('v4_s3b_run.py', 'v4_s3b_runtime.py'):
        if seal['code'][script] != sha(Path(__file__).with_name(script)):
            raise ValueError('source mismatch')
    records = {}
    for line in checked(dest/'traces.jsonl', seal['files']['traces.jsonl']).splitlines():
        row = json.loads(line)
        uid = row['uid']
        if uid in records or uid not in prompts:
            raise ValueError('duplicate or unexpected id')
        if (row['image'] != index[uid]['assets'][0]['image_sha256'] or
                row['prompt'] != sha256(prompts[uid].encode()).hexdigest()):
            raise ValueError('input mismatch')
        if not np.isfinite(row['seconds']) or row['seconds'] < 0:
            raise ValueError('invalid time')
        records[uid] = row
    if records.keys() != prompts.keys():
        raise ValueError('incomplete predictions')
    return records, seal


def decisions(row, question):
    category, names = parse(question)
    output = interpret(category, names[1:], row['answer'])
    analytic_output = interpret(category, names[1:], geometric_answer(row))
    reason = 'answered'
    if 'exception' in row:
        reason = 'exception_'+row['exception']
    elif not row.get('colors'):
        reason = 'pipeline_failure'
    elif output is None:
        reason = 'unmapped'
    elif not row['calls'] or not row['calls'][-1]['images']:
        raise ValueError('missing layout call')
    return dict(sympl=output, analytic=analytic_output, status=reason,
                seconds=row['seconds'], calls=len(row['calls']))


def summarize(ids, decisions_by_id, index, gold):
    rows = [decisions_by_id[i] for i in ids]
    a, b = [np.array([-1 if r[key] is None else r[key] for r in rows])
            for key in ('sympl', 'analytic')]
    y = np.array([gold[i] for i in ids])
    groups = np.array([index[i]['group'] for i in ids])
    common = (a >= 0) & (b >= 0)
    return dict(n=len(rows), clusters=len(set(groups)), sympl_correct=int((a == y).sum()),
                analytic_correct=int((b == y).sum()), analytic_missing=int((b < 0).sum()),
                common_n=int(common.sum()), common_sympl=int((a[common] == y[common]).sum()),
                common_analytic=int((b[common] == y[common]).sum()),
                paired_all=paired(groups, a, b, y),
                paired_common=paired(groups[common], a[common], b[common], y[common]) if common.any() else None,
                status=Counter(r['status'] for r in rows), vlm_calls=sum(r['calls'] for r in rows),
                mean_pipeline_seconds=float(np.mean([r['seconds'] for r in rows])))


def score(scope, dest):
    index, prompts = (inputs(scope, n) for n in ('index.json', 'sympl_prompts.json'))
    records, seal = read_traces(dest, index, prompts)
    outputs = {i: decisions(r, prompts[i]) for i, r in records.items()}
    gold = inputs(scope, 'gold.json')
    tables = {}
    for key, clean in [('real', False), ('real_disjoint', True)]:
        ids = [i for i in prompts if not clean or not index[i]['train_overlap']]
        if len(ids) != (1029 if clean else 1039):
            raise ValueError('unexpected overlap')
        tables[key] = {cat: summarize([i for i in ids if cat == 'all' or index[i]['sympl'] == cat],
                                      outputs, index, gold)
                       for cat in ('all', 'left/right', 'visibility', 'facing')}
    print(write(dest/'summary.json', dict(protocol='SymPL reconstructed real prompts',
                                          source=seal, results=tables, evidence_verified=False)))


if __name__ == '__main__':
    score(Path(sys.argv[1]), Path(sys.argv[2]))
