"""Score completed visual-control runs only. Usage: RUN REPLIES_DIR.

Check the preparation and inference seals and exact condition membership.
Score raw responses, retaining invalid, unavailable and common-case counts.
No model reads from this module. Timings only cover a single model call.
"""
from collections import Counter
import json
from pathlib import Path
import re
import sys

import numpy as np

from v4_s3_binding import compare
from v4_s3_population import checked, write
from v4_s3_replay import inputs, parse, SCOPE_SHA
from v4_s3_visual import SNAPSHOT


def interpret(question, condition, reply):
    """Return native index or None. Use upstream substring precedence for color."""
    category, names = parse(question)
    text = ' '.join(reply.lower().split()).strip(' .!?"\'')
    if condition == 'color':
        pair = ('red', 'blue') if category == 'facing' else ('yellow', 'black')
        return next((j for j, color in enumerate(pair) if color in text), None)
    if category == 'left_right':
        text = re.sub('^(?:on (?:the )?|the )', '', text)
        return {'left': 0, 'right': 1}.get(text)
    if category == 'visibility':
        return {'visible': 0, 'not': 1, 'not visible': 1}.get(text)
    text = text.removeprefix('the ')
    answers = [name.strip('"\'') for name in names[1:]]
    return answers.index(text) if answers.count(text) == 1 else None


def score(run, dest):
    receipt = json.loads((dest/'seal.json').read_bytes())
    seal = json.loads((run/'visual_v2/seal.json').read_bytes())
    if seal != receipt['inputs'] or seal['scope'] != SCOPE_SHA or seal['model'] != SNAPSHOT:
        raise ValueError('mismatched input runs')
    jobs = json.loads(checked(run/'visual_v2/jobs.json', seal['prompts']))
    prompts, index = (inputs(run, n) for n in ('sympl_prompts.json', 'index.json'))
    if set(jobs) != {uid for uid in prompts if not index[uid]['train_overlap']}:
        raise ValueError('missing questions')
    expected = {(i, n) for i, names in jobs.items() for n in names}
    methods = ('raw', 'grid', 'boxes', 'color')
    pred = {n: dict.fromkeys(jobs) for n in methods}
    timing = {n: {} for n in methods}
    for line in checked(dest/'replies.jsonl', receipt['replies']).splitlines():
        record = json.loads(line)
        uid, name = record['uid'], record['condition']
        if (uid, name) not in expected:
            raise ValueError('duplicate or unexpected response')
        expected.remove((uid, name))
        pred[name][uid] = interpret(prompts[uid], name, record['reply'])
        elapsed = record['seconds']
        if not np.isfinite(elapsed) or elapsed < 0:
            raise ValueError('invalid model time')
        timing[name][uid] = elapsed
    counts = Counter({n: len(times) for n, times in timing.items()})
    if expected or counts != receipt['counts'] or counts != seal['counts']:
        raise ValueError('incomplete response set')
    gold = inputs(run, 'gold.json')
    common = sorted(set.intersection(*(set(d) for d in timing.values())))
    out = {}
    for name in methods:
        a = pred[name]
        out[name] = dict(
            correct=sum(v == gold[i] for i, v in a.items()),
            unavailable=len(jobs)-counts[name],
            invalid=sum(v is None for v in a.values()) - (len(jobs)-counts[name]),
            vs_raw_all=compare(sorted(jobs), index, gold, a, pred['raw']),
            vs_raw_common=compare(common, index, gold, a, pred['raw']),
            mean_call_seconds_common=float(np.mean([timing[name][i] for i in common])))
    print(write(dest/'visual_metrics.json', dict(conditions=out, inference=receipt,
                                               evidence_verified=False)))


if __name__ == '__main__':
    score(Path(sys.argv[1]), Path(sys.argv[2]))
