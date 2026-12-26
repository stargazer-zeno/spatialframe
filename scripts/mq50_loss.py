"""Matched action-position regression for mq50_fit. NumPy only, one training fold.

Training-only labels are side and order. At inference the scorer sees only
anonymous contrasts. Convert a slot to human side using the supplied order.
"""
from collections import defaultdict
import numpy as np

from mq16_fit import require
from mq25_score import sign

ARMS = ("point", "change", "preserve", "degree", "all_pairs", "paired")


def edges(prompt, photo, source):
    """All unordered same-query pairs excluding repeated photos or source groups."""
    require(len(prompt) == len(photo) == len(source), "metadata")
    _, photo = np.unique(photo, return_inverse=True)
    _, source = np.unique(source, return_inverse=True)
    bins = defaultdict(list)
    for i, name in enumerate(prompt):
        bins[name].append(i)
    result = []
    for k, ids in enumerate(bins.values()):
        if len(ids) < 2:
            continue
        i, j = np.array(ids)[np.stack(np.triu_indices(len(ids), 1))]
        ok = (photo[i] != photo[j]) & (source[i] != source[j])
        if ok.any():
            result.append(np.column_stack((i[ok], j[ok], np.full(int(ok.sum()), k))))
    return np.vstack(result) if result else np.empty((0, 3), dtype=int)


def relation_links(prompt, photo, source, t, h):
    e = edges(prompt, photo, source)
    i, j = e[:, :2].T
    same_h, same_t = h[i] == h[j], t[i] == t[j]
    return dict(change=e[same_h & ~same_t], preserve=e[~same_h & same_t], all_pairs=e)


def counts(links):
    return {k: dict(pairs=len(e), prompts=len(np.unique(e[:, 2])),
                    rows=len(np.unique(e[:, :2]))) for k, e in links.items()}


def solve(x, side, h, prompt, photo, source):
    """Exactly minimize the quadratic objectives. Edge masses sum to one per type."""
    n, width = x.shape
    require(n > 1 and side.shape == h.shape == (len(prompt),) == (n,)
            and np.isfinite(x).all() and np.isin([side, h], [-1, 1]).all(), "training fold")
    t = side*h
    scale = np.sqrt(np.mean(x**2, axis=0))
    scale[scale < 1e-12] = 1.
    z = np.column_stack([x/scale, -t])
    point = (z.T @ z)/n
    links = relation_links(prompt, photo, source, t, h)
    terms, freq = {}, {}
    for name, e in links.items():
        if not len(e):
            terms[name] = freq[name] = point
            continue
        i, j, q = e.T
        nq = np.bincount(q)
        w = 1./(np.count_nonzero(nq)*nq[q])
        degree = .5*(np.bincount(i, weights=w, minlength=n)+np.bincount(j, weights=w, minlength=n))
        freq[name] = (z.T*degree) @ z
        delta = (z[i]-z[j])*np.sqrt(.5*w[:, None])
        terms[name] = delta.T @ delta
    mats = dict(point=point, change=.75*point+.25*terms["change"],
                preserve=.75*point+.25*terms["preserve"],
                degree=.5*point+.25*(freq["change"]+freq["preserve"]),
                all_pairs=.5*(point+terms["all_pairs"]),
                paired=.5*point+.25*(terms["change"]+terms["preserve"]))
    weights = {}
    for key in ARMS:
        mat = mats[key]
        a, b = mat[:-1, :-1]+.1*np.eye(width), -mat[:-1, -1]
        beta = np.linalg.solve(a, b)
        require(np.max(np.abs(a @ beta-b)) < 1e-8, "normal equation")
        weights[key] = beta/scale
    return weights, counts(links)


def predict(x, h, fallback, weights):
    require(np.isfinite(x).all() and h.shape == fallback.shape == (len(x),)
            and np.isin(h, [-1, 0, 1]).all() and np.isin(fallback, [-1, 0, 1]).all(),
            "inference")
    return {k: np.where(h == 0, fallback, h*sign(x @ beta)).astype(np.int8)
            for k, beta in weights.items()}


def contrast(scores):
    """Channel 6/7 is Red/red, 8/9 Blue/blue. First view has red on screen left."""
    require(scores.ndim == 3 and scores.shape[1:] == (2, 10) and np.isfinite(scores).all(),
            "two views")
    diff = np.logaddexp(scores[:, :, 8], scores[:, :, 9])-np.logaddexp(scores[:, :, 6], scores[:, :, 7])
    center = scores-scores.mean(axis=2, keepdims=True)
    return .5*np.column_stack((center[:, 0]-center[:, 1], diff[:, 0]-diff[:, 1]))
