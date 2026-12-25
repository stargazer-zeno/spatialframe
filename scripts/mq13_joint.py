"""Diagnostic only: project sealed eight-question scores onto the 24 object
assignments. Run mq13_joint.py RUN NEW_JSON after mq13_read.py. Uses all
eight prompts together and an explicit answer structure, never the main score.
"""
import argparse
from itertools import permutations
from pathlib import Path
import json
import numpy as np

from mq8_data import dump
from mq10_crops import REVISIONS
from mq13_data import MODES, SEED
from mq13_read import compare, decisions, load_scores, targets

PERM = np.array(list(permutations(range(4))))
# The right object in one view is the left object in the opposite view.
ROLES = np.array([0,2,1,3,2,0,3,1])


def joint(scores, ordering):
    # Each row's log-softmax offset is common to every full assignment.
    assert scores.shape == ordering.shape == (8,4)
    assert np.isfinite(scores).all()
    semantic = np.take_along_axis(scores, ordering.argsort(1), axis=1)
    totals = semantic[np.arange(8)[None,:],PERM[:,ROLES]].sum(1)
    winners = np.flatnonzero(totals == totals.max())
    if len(winners) != 1:
        return np.full(8,-1)
    return PERM[winners[0], ROLES]


def metric(scores, y, order):
    assert (y[:,::2][:,ROLES] == y).all()
    pred = np.stack([joint(s,o) for s,o in zip(scores,order)])
    good = (pred == y)
    return dict(correct=int(good.sum()), eight=int(good.all(1).sum()),
                tied_groups=int((pred[:,0] < 0).sum()))


def pair_sensitivity(hits, donors):
    """Pair mutually borrowing clusters into 8 resampling units."""
    assert donors == [(i+16)%32 for i in range(32)]
    assert hits.shape == (32,6,8)
    # 16 clusters of 2 groups each. Row indices 0 and 8 borrow from each other.
    pair_index = np.arange(16).reshape(2,8).T.reshape(16)
    x = hits.reshape(16,2,6,8)[pair_index].transpose(0,2,1,3).reshape(16,6,16)
    draws = np.random.default_rng(SEED).integers(0,8,size=(10000,8))
    return compare(x[:,0],x[:,1],draws)


def score(run):
    sealed = {k:load_scores(run,k) for k in REVISIONS}
    y, order = targets(run)
    donors = json.loads((run/"plan/split.json").read_bytes())["donors"]
    out = {}
    for model, a in sealed.items():
        a = a.reshape(order.shape)
        obj, _ = decisions(a,order)
        out[model] = dict(
            wrong_eight_pairs=pair_sensitivity(obj == y, donors),
            joint={mode:metric(a[:,j],y[:,j],order[:,j]) for j,mode in enumerate(MODES)})
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    p.add_argument("output",type=Path)
    a = p.parse_args()
    result = score(a.run)
    dump(a.output,result)
    print(json.dumps(result))
