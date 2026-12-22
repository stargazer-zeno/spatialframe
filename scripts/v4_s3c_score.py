"""Audit and score two complete S3c sealed runs. Usage: S3A_RUN S3C_RUN NEW_OUTPUT.

Verify source, coverage and observation replay before reading gold. Derive
COMFORT targets independently from the upstream English convention, compute
paired cluster intervals and write aggregate tables with receipt hashes.
"""
from collections import Counter, defaultdict
from itertools import combinations
import json
import math
from pathlib import Path
import sys

import numpy as np

from mirrorframe.plane_tools_v4 import decide, lateral_sign, parse
from v4_s3_assets import sha
from v4_s3_population import ASSETS, PINS, REPORT, checked, write
from v4_s3_replay import inputs, SCOPE_SHA
from v4_s3_score import paired, SEED

FRAMES = ('camera', 'addressee', 'intrinsic')
POLICIES = ('continuous', 'camera_only', 'reverse', 'side_only', 'image_centers', 'center_prior')


def verify(path, expected):
    seal = json.loads((path/'seal.json').read_bytes())
    protocol = json.loads(checked(path/'protocol.json', seal['protocol']))
    if protocol['scope'] != SCOPE_SHA or protocol['n'] != len(expected):
        raise ValueError('scope')
    for name, digest in protocol['code'].items():
        if name == 'v3_s2_build_corpus.py':
            base = Path('/root/nas/spatialframe_tasks/symguard-v3/scripts')
        else:
            base = Path('scripts') if name.startswith('v4_') else Path('src/mirrorframe')
        checked(base/name, digest)
    files = {n: json.loads(checked(path/n, h)) for n, h in seal['files'].items()}
    if set(files['predictions.json']) != set(expected):
        raise ValueError('incomplete prediction set')
    return files, protocol, seal


def answer(q, value):
    if value is None:
        return -1
    choices = [o.lower() for o in q['options']]
    if len(set(choices)) != len(choices):
        raise ValueError('ambiguous option')
    return choices.index(value.lower())


def metrics(a, y):
    return dict(n=len(a), available=int((a >= 0).sum()), correct=int((a == y).sum()),
                accuracy=100*float((a == y).mean()))


def table(ids, index, pred, gold, methods, cluster=None):
    y = np.array([gold[i] for i in ids])
    groups = [index[i]['group'] if cluster is None else cluster[i] for i in ids]
    arrays = {m: np.array([pred[i][m] for i in ids]) for m in methods}
    return dict(groups=len(set(groups)), scores={m: metrics(a, y) for m, a in arrays.items()},
                delta={m: paired(groups, arrays[methods[0]], arrays[m], y) for m in methods[1:]})


def natural_report(index, questions, records, gold):
    pred, by = {}, defaultdict(list)
    for i, r in records.items():
        meta = index[i]
        pred[i] = {m: answer(questions[i], r[m]) for m in ('answer', 'control')}
        name = meta['dataset']
        by[name].append(i)
        by[name+'/'+meta['subset']].append(i)
        if not meta['train_overlap']:
            by[name+'/nonoverlap'].append(i)
            by[name+'/'+meta['subset']+'/nonoverlap'].append(i)
        if r['tool'] == 'direction':
            by[name+'/Relation/'+('marked' if r['marked'] else 'unmarked')].append(i)
    result = {}
    for name, ids in by.items():
        tools = {records[i]['tool'] for i in ids}
        methods = ['answer']
        if len(tools) == 1 and 'predicate' not in tools:
            methods.append('control')
        result[name] = table(ids, index, pred, gold, methods)
        result[name]['route'] = Counter(records[i]['reason'] for i in ids)
    return result


def reference(req, row):
    """Scoring only. English mixed camera/observer, fixed object orientation."""
    front = req.relation in ('in front of', 'behind')
    if req.frame == 'intrinsic':
        release = row['release']
        if not release.endswith(('_left', '_right')):
            raise ValueError(release)
        shift = 270 if release.endswith('_left') else 90
    else:
        shift = (90 if req.frame == 'addressee' else 0) + (180 if front else 0)
    c = math.cos(math.radians(row['rotation_deg']+shift))
    return ('Yes' if c > 1e-10 else 'No'), abs(c) < 1e-10


def validate(index, questions, files):
    obs, rows, times = (files[k+'.json'] for k in ('observations', 'predictions', 'times'))
    by_image = defaultdict(dict)
    pred, requests = {}, {}
    for uid, r in rows.items():
        key = index[uid]['assets'][0]['image_sha256']
        q = questions[uid]
        req = requests[uid] = parse(q['question'])
        if req.frame != index[uid]['subset'] or req.frame in by_image[key]:
            raise ValueError('duplicate or inconsistent frame')
        by_image[key][req.frame] = uid
        raw = {m: decide(req, obs[key], m) for m in POLICIES}
        if r != dict(tools=req.tools, predictions=raw):
            raise ValueError('replay mismatch')
        pred[uid] = {m: answer(q, v and v['answer']) for m, v in raw.items()}
    if (set(by_image) != set(obs) or len(obs) != 3600 or times['crops'] != 2880 or
            len(times['orientation_batch_seconds'])*times['batch'] != times['crops']):
        raise ValueError('observation coverage')
    triplets = []
    for key, frames in by_image.items():
        ids = list(frames.values())
        if (len({index[i]['group'] for i in ids}) != 1 or
                len({(requests[i].relation, requests[i].anchor, requests[i].target) for i in ids}) != 1):
            raise ValueError('image matching')
        if set(frames) == set(FRAMES) and 'angles' in obs[key]:
            triplets.append([frames[f] for f in FRAMES])
        elif set(frames) != {'camera'} or 'angles' in obs[key]:
            raise ValueError('unexpected frame set')
    if len(triplets) != 2880:
        raise ValueError('triplets')
    return pred, requests, triplets


def pairs(a, b, y, z):
    valid = (a >= 0) & (b >= 0)
    result = {}
    for label, mask in [('all', np.ones(len(y), dtype=bool)), ('change', y != z), ('keep', y == z)]:
        result[label] = dict(n=int(mask.sum()), both=int((mask & (a == y) & (b == z)).sum()),
                             transition=int((mask & valid & ((a != b) == (y != z))).sum()))
    return result


def triplet_report(index, requests, triplets, pred, gold):
    y = np.array([[gold[i] for i in row] for row in triplets])
    clusters = [index[r[0]]['group'] for r in triplets]
    nouns = [requests[r[0]].anchor for r in triplets]
    result, success = {}, {}
    for m in POLICIES:
        p = np.array([[pred[i][m] for i in row] for row in triplets])
        success[m] = (p == y).all(1).astype(int)
        result[m] = dict(all_correct=int(success[m].sum()), pairs={
            FRAMES[i]+'_'+FRAMES[j]: pairs(p[:, i], p[:, j], y[:, i], y[:, j])
            for i, j in combinations(range(3), 2)})
    perfect = np.ones(len(y), dtype=int)
    for m in POLICIES[1:]:
        result[m]['delta_vs_control'] = {
            k: paired(g, success[POLICIES[0]], success[m], perfect)
            for k, g in [('trajectory', clusters), ('object', nouns)]}
    return dict(n=len(y), trajectories=len(set(clusters)), objects=len(set(nouns)), methods=result)


def comfort_report(index, questions, validated, gold, observations):
    pred, requests, triplets = validated
    filename = 'sealed_gold/COMFORT.jsonl'
    digest = json.loads(checked(REPORT/'seal.json', PINS['seal.json']))['manifests'][filename]
    by = defaultdict(list)
    angles = defaultdict(set)
    seen = set()
    for row in map(json.loads, checked(ASSETS/filename, digest).splitlines()):
        if row['ambiguous_reference'] or row['repeated_endpoint']:
            continue
        i = row['id']
        req = requests[i]
        target, edge = reference(req, row)
        if (i in seen or questions[i]['options'] != ['Yes', 'No'] or
                gold[i] != row['answer_index'] or answer(questions[i], target) != gold[i]):
            raise ValueError('native target mismatch')
        seen.add(i)
        angles[index[i]['group'], req.frame].add(row['rotation_deg'] % 360)
        by['all'].append(i)
        by[req.frame].append(i)
        by['boundary' if edge else 'interior'].append(i)
        by[req.frame+'/'+req.relation].append(i)
        if req.frame == 'intrinsic':
            by['object/'+req.anchor].append(i)
            # Evaluate the sign using release metadata only after prediction.
            angles_oa = observations[index[i]['assets'][0]['image_sha256']]['angles']
            direction = lateral_sign(*angles_oa)
            side = 1 if row['release'].endswith('_right') else -1
            label = 'undefined'
            if direction and abs(direction[0]) > 1e-8:
                label = 'aligned' if direction[0]*side > 0 else 'opposite'
            by['heading/'+label].append(i)
        if req.frame == 'camera':
            by['sphere' if req.target.endswith('sphere') else 'camera_triplet'].append(i)
    if set(pred) != seen or len(angles) != 260 or any(len(x) != 36 for x in angles.values()):
        raise ValueError('incomplete rotations')
    return dict(reference_sha256=digest, checked=len(seen), frame_trajectories=len(angles),
                strata={k: table(ids, index, pred, gold, POLICIES) for k, ids in by.items()},
                triplets=triplet_report(index, requests, triplets, pred, gold))


def audit(scope, run, out):
    index, questions = (inputs(scope, n) for n in ('index.json', 'questions.json'))
    raw = {}
    details = {}
    for name, datasets in [('main', ['COMFORT']), ('natural', ['CV-Bench', 'BLINK'])]:
        ids = [i for i, r in index.items() if r['dataset'] in datasets]
        raw[name], protocol, seal = verify(run/name, ids)
        details[name] = dict(protocol=protocol, seal=seal, sha256=sha(run/name/'seal.json'))
    validated = validate(index, questions, raw['main'])
    gold = inputs(scope, 'gold.json')
    comfort = comfort_report(index, questions, validated, gold, raw['main']['observations.json'])
    natural = natural_report(index, questions, raw['natural']['predictions.json'], gold)
    times = dict(raw['main']['times.json'])
    batches = times.pop('orientation_batch_seconds')
    times.update(orientation_seconds=sum(batches), batches=len(batches),
                 p50_batch_seconds=float(np.median(batches)), p95_batch_seconds=float(np.quantile(batches, .95)))
    out.mkdir(parents=True)
    receipts = {name: write(out/name, data) for name, data in [
        ('comfort.json', comfort), ('natural.json', natural), ('timings.json', times)]}
    print(write(out/'audit.json', dict(inputs=details, outputs=receipts, scorer=sha(Path(__file__)),
                                     scope=SCOPE_SHA, evidence_verified=False,
                                     bootstrap=dict(seed=SEED, samples=10000))))


if __name__ == '__main__':
    audit(*map(Path, sys.argv[1:]))
