"""Fit a residual two-action answer policy on frozen model scores and detector geometry.

Run from the checkout with an unused output directory. Writes fitted heads, validation
predictions and counts for exact correctness-reward and matched cross-entropy training.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


TRAIN = Path('artifacts/runs/native_answer_rl_20261121T060227Z_pengxingchen-91')
VAL = Path('artifacts/runs/native_tool_val_20261121T024424Z_pengxingchen-91')
BIND = Path('reports/native_answer_rl_v1/bindings.json')
PARTS = {'hand': [9], 'arm': [7, 9], 'elbow': [7], 'shoulder': [5], 'leg': [13, 15],
         'foot': [15], 'ankle': [15], 'knee': [13], 'wrist': [9], 'eye': [1], 'ear': [3]}


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def pose_features(tool, part):
    """Signed evidence for anatomical left, using COCO left/right point pairs."""
    obs = tool.get('observations') or {}
    box = obs.get('target_box')
    pose = tool.get('raw_pose') or {}
    points = pose.get('points', [])
    scores = pose.get('scores', [])
    indexes = PARTS.get(part, [])
    if not box or not indexes or max(indexes) + 1 >= min(len(points), len(scores)):
        return [0., 0.]
    center = (np.asarray(box[:2]) + box[2:]) / 2
    scale = max(np.linalg.norm(np.subtract(box[2:], box[:2])), 1.)
    distance = []
    for side in (0, 1):
        visible = [i + side for i in indexes if scores[i + side] >= 0.25]
        if not visible:
            return [0., 0.]
        distance.append(min(np.linalg.norm(points[i] - center) for i in visible))
    margin = np.tanh((distance[1] - distance[0]) / scale)
    return [margin, margin * np.exp(-min(distance) / scale)]


def features(view, meta, tool):
    options = [s.split('.', 1)[1].strip().lower() for s in view['options']]
    assert set(options) == {'left', 'right'}
    left = options.index('left')
    base = view['reference'][left] - view['reference'][1-left]
    marked = float(view['used'])
    geo = pose_features(tool, meta['part'])
    return base, [1., marked, *geo], left


def answer(head, view, meta, tool):
    """Score one human question from a loaded head, view logits and its own tool result."""
    base, x, left = features(view, meta, tool if view['used'] else {})
    margin = base + np.dot(x, head)
    return 'AB'[left if margin > 0 or (margin == 0 and left == 0) else 1-left]


def load(split):
    bindings = json.loads(BIND.read_text())
    views = TRAIN / (split + '_views.jsonl')
    assert hashlib.sha256(views.read_bytes()).hexdigest() == bindings[views.name]
    root = TRAIN if split == 'train' else VAL
    route_file = root / ('routes.jsonl' if split == 'train' else 'packet.jsonl')
    route = {r['id']: r for r in rows(route_file)}
    gold_dir = 'native_final_review_v2' if split == 'train' else 'native_official_v3'
    gold = {r['id']: r for r in rows(Path('data/annotations') / gold_dir / (split + '_gold.jsonl'))}
    samples = []
    for v in rows(views):
        key = v['id']
        m = route[key]
        if m['category'] != 'human':
            continue
        assert gold[key]['family'] == 'human2' and m['question'] == v['question']
        tool = {}
        if v['used']:
            record = json.loads((root / 'results' / (key + '.json')).read_text())['observation']
            assert record['question_id'] == key and record['input_identity']['image_sha256'] == m['image_sha256']
            tool = record.get('tool') or {}
        base, x, left = features(v, m, tool)
        y = int('AB'.index(gold[key]['answer']) == left)
        samples.append((key, base, x, y, left))
    return samples


def arrays(samples):
    return (np.array([r[1] for r in samples]), np.array([r[2] for r in samples]),
            np.array([r[3] for r in samples]))


def fit(samples, method):
    base, x, y = arrays(samples)
    def loss(w):
        direction = 2*y-1
        margin = direction * (base + x @ w)
        p = np.exp(-np.logaddexp(0, -margin))
        reg = 0.005
        if method == 'RL':
            value, derivative = -p, -p*(1-p)
        else:
            value, derivative = np.logaddexp(0, -margin), p-1
        return value.mean()+reg*w@w/2, x.T@(derivative*direction)/len(y)+reg*w
    w = np.zeros(x.shape[1])
    for _ in range(12000):
        _, grad = loss(w)
        if np.linalg.norm(grad) < 1e-8:
            break
        w -= grad
    assert np.linalg.norm(grad) < 1e-8 and np.linalg.norm(w) > 0
    return w


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    train = load('train')
    heads = {m:fit(train,m).tolist() for m in ('RL','CE')}
    (out/'heads.json').write_text(json.dumps(heads,indent=2))
    heads = json.loads((out/'heads.json').read_text())
    val = load('val')
    assert len(train)==1260 and len(val)==363 and not {r[0] for r in train} & {r[0] for r in val}
    base,x,y = arrays(val)
    counts = {}
    with (out/'predictions.jsonl').open('w') as f:
        for i,(key,b,feat,target,left) in enumerate(val):
            logits = {'Init':b, **{m:float(b+x[i]@w) for m,w in heads.items()}}
            pred = {m:'AB'[left if z>0 or (z==0 and left==0) else 1-left] for m,z in logits.items()}
            answer = 'AB'[left if target else 1-left]
            for m,a in pred.items():
                counts[m] = counts.get(m,0)+int(a==answer)
            print(json.dumps(dict(id=key,base=b,features=feat,left=left,logits=logits,predictions=pred)),file=f)
    (out/'scores.json').write_text(json.dumps(counts,indent=2))
    print(counts)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    run(parser.parse_args().out)
