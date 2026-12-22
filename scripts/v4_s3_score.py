"""Verify sealed S3 geometry traces and calculate exploratory paired intervals.

Usage: RUN. Open native labels only in this scoring program. Check rendered RGB,
entity identity, coverage and prompt-to-option mapping. Write RUN/audit.json.
"""
from collections import Counter
import io
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
from PIL import Image

from v4_s3_population import checked, sha256, write
from v4_s3_replay import SCOPE_SHA, inputs, parse

METHODS = ('partition', 'continuous', 'planar_mode', 'planar_fused')
PAIRS = [('layout.partition', 'layout.continuous'),
         ('reproject.partition', 'reproject.continuous'),
         ('reproject.partition', 'layout.partition'),
         ('layout.planar_mode', 'layout.continuous'),
         ('layout.planar_fused', 'layout.planar_mode')]
SEED = 20261222


def verify(run, stream, uids):
    directory = run/stream
    seal = json.loads((directory/'seal.json').read_bytes())
    traces = json.loads(checked(directory/'traces.json', seal['traces']))
    if seal['scope'] != SCOPE_SHA or set(traces) != uids:
        raise ValueError('scope mismatch')
    with ZipFile(io.BytesIO(checked(directory/'layouts.zip', seal['images']))) as archive:
        expected = [uid+'.png' for uid, r in traces.items() if not r['failure']]
        if sorted(archive.namelist()) != sorted(expected):
            raise ValueError('incomplete renders')
        for name in expected:
            with Image.open(io.BytesIO(archive.read(name))) as image:
                if image.size != (512, 512) or image.mode != 'RGB':
                    raise ValueError('invalid canvas')
                if sha256(image.tobytes()).hexdigest() != traces[name[:-4]]['rgb_sha256']:
                    raise ValueError('pixels changed')
    return traces, seal


def paired(groups, a, b, y):
    """Question-weighted accuracy difference, resampling whole image sources."""
    _, idx = np.unique(groups, return_inverse=True)
    n = np.bincount(idx)
    wins = (a == y) & (b != y)
    losses = (b == y) & (a != y)
    delta = wins.astype(int) - losses.astype(int)
    d = np.bincount(idx, weights=delta)
    rng = np.random.default_rng(SEED)
    samples = []
    for _ in range(40):
        draw = rng.integers(len(n), size=(250, len(n)))
        samples.extend(100 * d[draw].sum(1) / n[draw].sum(1))
    return dict(net_pp=100*delta.mean(), ci95_pp=np.quantile(samples, [.025, .975]).tolist(),
                wins=int(wins.sum()), losses=int(losses.sum()), changed=int((a != b).sum()),
                both_valid_changes=int(((a != b) & (a >= 0) & (b >= 0)).sum()))


def summaries(ids, index, rows, gold):
    y = np.array([gold[i] for i in ids])
    groups = [index[i]['group'] for i in ids]
    preds, counts, failures = {}, {}, {}
    for stream, traces in rows.items():
        failures[stream] = Counter(traces[i]['failure'] or 'rendered' for i in ids)
        for method in METHODS:
            name = stream+'.'+method
            values = [traces[i].get(method) for i in ids]
            if not set(values) <= {None, 0, 1}:
                raise ValueError('nonbinary answer')
            a = preds[name] = np.array([-1 if v is None else v for v in values])
            counts[name] = dict(correct=int((a == y).sum()), answered=int((a >= 0).sum()),
                                percent=100*(a == y).mean())
    diffs = {a+' minus '+b: paired(groups, preds[a], preds[b], y) for a, b in PAIRS}
    return dict(n=len(ids), sources=len(set(groups)), counts=counts, paired=diffs, coverage=failures)


def score(run):
    index, prompts, questions = (inputs(run, n) for n in
                                 ('index.json', 'sympl_prompts.json', 'questions.json'))
    rows, seals = {}, {}
    for name in ('layout', 'reproject'):
        rows[name], seals[name] = verify(run, name, set(prompts))
    if seals['reproject']['parent'] != seals['layout']['traces']:
        raise ValueError('incompatible runs')
    ids = []
    for uid, q in prompts.items():
        category, names = parse(q)
        opts = {'left_right': ['on the left', 'on the right'], 'visibility': ['in front of', 'behind'],
                'facing': list(names[1:])}[category]
        if opts != [o.lower() for o in questions[uid]['options']]:
            raise ValueError('answer ordering mismatch')
        a, b = (v[uid] for v in rows.values())
        if index[uid]['train_overlap']:
            if any(r['failure'] != 'train_overlap' for r in [a, b]):
                raise ValueError('train overlap')
            continue
        if a['failure'] and a != b:
            raise ValueError('failure mismatch')
        if not b['failure'] and (a['ids'] != b['ids'] or a['names'] != b['names']):
            raise ValueError('different entities')
        for r in [a, b]:
            if not r['failure'] and (r['category'] != category or tuple(r['names']) != names):
                raise ValueError('prompt drift')
        ids.append(uid)
    if len(ids) != 1029:
        raise ValueError('incomplete population')
    gold = inputs(run, 'gold.json')
    subsets = {cat: [i for i in ids if index[i]['sympl'] == cat]
               for cat in ('left/right', 'visibility', 'facing')}
    subsets['all'] = ids
    results = {cat: summaries(keys, index, rows, gold) for cat, keys in subsets.items()}
    audit = dict(run=str(run), protocol='shared v3 perception, deterministic layout readout',
                 evidence_verified=False, bootstrap=dict(seed=SEED, samples=10000, cluster='source_group'),
                 seals=seals, results=results)
    print(write(run/'audit.json', audit))
    for label, sub in results.items():
        print(label, sub['n'], {k: v['correct'] for k, v in sub['counts'].items()})
    print(results['all']['paired'])


if __name__ == '__main__':
    score(Path(sys.argv[1]))
