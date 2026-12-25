"""Explore which *other* answers are selected. Run after mq13_read.py.

Usage from root: mq13_roles.py RUN NEW_JSON [--data DATA]. Consumes sealed predictions and
training labels, no additional inference. Positions refer to the original
camera order. The candidate associated with a background is a proxy derived
from other questions. It is never counted as a correct left/right answer.
"""
import argparse
import json
import re
from pathlib import Path
import numpy as np

from mq8_data import checked, digest, dump
from mq10_crops import REVISIONS
from mq13_data import CHOICES, LETTERS, MODES, SEED, SUFFIX, TRAIN, normal, parse_input
from mq13_read import compare, decisions, load_scores, targets


def roles(y):
    """Find source view by its original, unique left label. Handle reversed lists."""
    assert y.shape[1:] == (6,8)
    left = y[:,0,::2]
    right = y[:,0,1::2]
    assert (np.sort(left,axis=1) == np.arange(4)).all()
    assert (right == np.roll(left,2,axis=1)).all()
    # L(v+1) = R(v-1) is the candidate behind the anchor when viewed at v,
    # given the MindCube Among four-wall convention. L(v-1) is opposite.
    src = (left[:,None,None,:] == y[:,:,::2,None]).argmax(-1)
    g = np.arange(len(y))[:,None,None]
    assert (left[g,src] == y[:,:,::2]).all() and (right[g,src] == y[:,:,1::2]).all()
    bg = left[g,(src+1)%4].repeat(2,axis=2)
    far = left[g,(src-1)%4].repeat(2,axis=2)
    other = y.reshape(*y.shape[:2],4,2)[...,::-1].reshape(y.shape)
    r = np.stack([y,other,bg,far],axis=-1)
    assert (np.sort(r,axis=-1) == np.arange(4)).all()
    return r


def analyze(pred, y):
    r = roles(y)
    bins = pred[...,None] == r
    assert np.array_equal(bins.sum(-1),pred>=0)
    assoc = bins[...,2]
    flip = y[:,0] != y[:,5]
    assert np.array_equal(flip,r[:,0,:,2] != r[:,5,:,2])
    modes = {}
    for j,m in enumerate(MODES):
        same = (pred[:,j,::2] == pred[:,j,1::2]) & (pred[:,j,::2]>=0)
        modes[m] = dict(counts=bins[:,j].sum((0,1)).tolist(),
                        tie=int((pred[:,j]<0).sum()), same_both_sides=int(same.sum()),
                        same_both_background=int((assoc[:,j,::2]&assoc[:,j,1::2]).sum()))
    paired = {}
    for k,mask in (("change",flip),("hold",~flip)):
        paired[k] = dict(n=int(mask.sum()), both_background=int((mask&assoc[:,0]&assoc[:,5]).sum()),
                         old_background_after_swap=int((mask&(pred[:,5]==r[:,0,:,2])).sum()),
                         new_background_after_swap=int((mask&assoc[:,5]).sum()))
    draws = np.random.default_rng(SEED).integers(0,16,size=(10000,16))
    return dict(modes=modes,swap=paired,
                background_full_vs_text=compare(assoc[:,0],assoc[:,2],draws))


def behind_check(data, run, y):
    """Test candidate identities against original 'behind me' questions, never model inputs."""
    path = data/"raw/MindCube_train.jsonl"
    assert digest(path) == TRAIN
    jobs = checked(run/"plan","public.jsonl","public.seal.json")
    idx = {tuple(img["path"] for img in r["paths"]):i for i,r in enumerate(jobs[::48])}
    assert len(idx) == len(y)
    options = [parse_input(dict(id="among_check",images=r["paths"],
                           question=r["prompt"].removesuffix(SUFFIX)))[0][3] for r in jobs[::48]]
    bg = roles(y)[:,0,::2,2]
    used = set()
    agree = 0
    for line in path.read_bytes().splitlines():
        r = json.loads(line)
        i = idx.get(tuple(r["images"]))
        if i is None:
            continue
        stem, _, opts = r["question"].partition("? ")
        m = re.search(r"facing the same direction as shown in image ([1-4]), what is behind me$",stem)
        if not m:
            continue
        v = int(m[1])-1
        assert (i,v) not in used
        used.add((i,v))
        words = list(map(normal,CHOICES.fullmatch(opts.strip()).groups()))
        assert sorted(words) == list(options[i])
        answer = words[LETTERS.index(r["gt_answer"])]
        # Behind the observer at v is beyond the anchor in the opposite camera.
        agree += int(answer == options[i][bg[i,(v+2)%4]])
    return dict(available=len(used),matched=agree,missing=4*len(y)-len(used))


def score(run, data=None):
    sealed = {k:load_scores(run,k) for k in REVISIONS}
    y,order = targets(run)
    out = dict(post_hoc=True, columns=["correct","opposite_side","background_proxy","opposite_background_proxy"],
                models={k:analyze(decisions(a.reshape(order.shape),order)[0],y) for k,a in sealed.items()})
    if data is not None:
        out['observer_behind'] = behind_check(data,run,y)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--data",type=Path, help="Verify against other native questions from the same train file")
    a = p.parse_args()
    dump(a.output,score(a.run,a.data))
