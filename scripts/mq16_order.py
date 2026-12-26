"""Post-hoc controls for MQ16. Run mq16_order.py RUN NEW.json.

Only sealed training features are needed. Fit the semantic side once per
fold and evaluate each question in each option order. Publish totals only.
"""
import argparse
from pathlib import Path

import numpy as np

from mq8_data import dump, digest
from mq16_features import MODES, SEED
from mq16_fit import code, load, require, ridge, verify
from mq16_score import Cluster, arm, pairs
from mq16_transfer import open_patch


def train_views(first, second, target):
    """Mean loss over two prompts, with unit ridge in the mean-view scale."""
    return ridge((first + second) / 2, target, [(first - second) / 2])


def predict(first, second, y, folds):
    """No test label touches its own fold's weights or choice of view."""
    choice = np.random.default_rng(SEED).integers(0, 2, len(y)).astype(bool)
    outputs = {key: np.empty((2, len(y))) for key in ('original', 'random', 'both')}
    require(set(folds) == set(range(4)), 'unexpected folds')
    for k in range(4):
        train = folds != k
        a, b, target = first[train], second[train], y[train]
        selected = np.where(choice[train, None], b, a)
        heads = {'original': ridge(a, target), 'random': ridge(selected, target),
                 'both': train_views(a, b, target)}
        for key, (w, intercept) in heads.items():
            for j, view in enumerate((first, second)):
                outputs[key][j, ~train] = view[~train] @ w + intercept
    require(all(np.isfinite(v).all() for v in outputs.values()), 'invalid prediction')
    return outputs


def summarize(scores, y, rows, parts, ix):
    hits = {key: (np.sign(values) == y).all(axis=0) for key, values in scores.items()}
    both_pairs = {key: ok[ix].all(axis=1) for key, ok in hits.items()}
    stats = {}
    for key, v in scores.items():
        p, q = np.sign(v)
        per_part = {}
        for part in sorted(set(parts)):
            sel = parts == part
            mask = sel[ix[:, 0]]
            per_part[str(part)] = dict(n=int(sel.sum()), both_orders=int(hits[key][sel].sum()),
                                       pairs=int(mask.sum()), four=int(both_pairs[key][mask].sum()))
        stats[key] = dict(original=arm(p, y, ix), swapped=arm(q, y, ix),
                          both_orders=int(hits[key].sum()), four=int(both_pairs[key].sum()),
                          changed=int((p != q).sum()), parts=per_part)
    questions = np.array([r['question'] for r in rows])
    all_rows, matched = Cluster(questions), Cluster(questions[ix[:, 0]])
    comparisons = {}
    for key in ('original', 'random'):
        comparisons[key] = dict(both_orders=all_rows.diff(hits['both'], hits[key]),
                                four=matched.diff(both_pairs['both'], both_pairs[key]))
    return dict(arms=stats, both_vs=comparisons)


def audit(run):
    rows, idx, y, folds, archives, _ = verify(run)
    parts = np.array([v['part'] for v in idx])
    ix = pairs(rows, y)
    first = {}
    canonical = np.array([first.setdefault((r['question'], tuple(r['options'])), i)
                          for i, r in enumerate(rows)])
    require(np.array_equal(folds, folds[canonical]), 'repeated prompt across folds')
    seal = load(run / 'fit' / 'seal.json')
    require(seal['code'] == code('fit') and seal['inputs'] == digest(run / 'plan' / 'seal.json'),
            'fit version')
    results = {}
    for model, (h, *_) in archives.items():
        require(seal['sources'][model] == digest(run / model / 'seal.json'), 'changed source')
        a, b = (h[MODES.index(mode), :, -1].astype(float) for mode in ('native', 'swap'))
        scores = predict(a, b, y, folds)
        result = summarize(scores, y, rows, parts, ix)
        f = run / 'fit' / (model + '.margins.npz')
        require(digest(f) == seal['files'][f.name], 'changed scores')
        with np.load(f, allow_pickle=False) as m:
            require(np.allclose(scores['original'][0], m['last'], rtol=0, atol=1e-7), 'replay')
            p = np.sign(m['last_text'])
            result['text_first'] = arm(p[canonical], y, ix)
            result['text_pair_sign_changes'] = int((p[ix[:, 0]] != p[ix[:, 1]]).sum())
            require(result['text_first']['both'] == 0, 'inconsistent identical prompt')
        patch, _ = open_patch(run, model, rows)
        i, j = patch['selected'], patch['donor']
        z = patch['scores'].astype(float)
        margins = z[:, :, 1] - z[:, :, 0]
        delta = (margins[3] - margins[4]) * y[j]
        result['transfer'] = {}
        for group, labels in {'ear_eye': ['ear', 'eye'], 'hand': ['hand'],
                              'remaining': ['foot', 'leg', 'arm']}.items():
            mask = np.isin(parts[i], labels) & (y[i] != y[j])
            result['transfer'][group] = dict(n=int(mask.sum()), positive=int((delta[mask] > 0).sum()),
                                             delta=float(delta[mask].mean()) if mask.any() else None)
        results[model] = result
    return dict(seed=SEED, unique_prompts=len(first), models=results, code=code('order'),
                fit=digest(run / 'fit' / 'seal.json'), numpy=np.__version__)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    dump(args.out, audit(args.run))
