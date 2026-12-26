"""Aggregate geometry, paired rankings and conditional order checks for mq26_score.

All inputs are aligned NumPy arrays. Outputs contain counts and rates only.
"""
import numpy as np

from mq16_fit import require
from mq25_data import SEED
from mq25_score import sign
from mq26_fit import TARGETS, FOLDS

CELLS = ("--", "-+", "+-", "++")
DRAWS = 5000


def cells(y):
    return {k: (y[:, 0] == s) & (y[:, 2] == h)
            for k, (s, h) in zip(CELLS, [(-1, -1), (-1, 1), (1, -1), (1, 1)])}


def coverage(data):
    s, w, h, d = data["y"].T
    ok, common = data["ok"], data["common"]
    fold, q = data["fold"], data["prompt"]

    def count(u):
        return dict(n=int(u.sum()), rare=int((u & (h > 0)).sum()), prompts=len(set(q[u])),
                    folds=np.bincount(fold[u], minlength=4).tolist(),
                    fallbacks=np.bincount(data["fallback"][u], minlength=3).tolist(),
                    cross=np.bincount(data["cross"][u]+1, minlength=3).tolist())

    masks = dict(all=h != 0, shoulder=s != 0, wrist=w != 0, shoulder_gap=ok[:, 0],
                 then_wrist=ok[:, :2].all(1), common=common, removed=~common)
    for j, k in enumerate(TARGETS[:3]):
        masks[k+"_narrow"] = (data["y"][:, j] != 0) & ~ok[:, j]
    masks["H_fallback"] = data["fallback"] > 0
    out = {key: count(u) for key, u in masks.items()}
    for key, u in (("wide", s != 0), ("strict", common)):
        out[key] = {name: count(m & u) for name, m in cells(data["y"]).items()}
        out[key]["agree"] = count(u & (d < 0))
        out[key]["conflict"] = count(u & (d > 0))
    out["transitions"] = {k: count(common & (s != w if a else s == w)
                                   & (w != h if b else w == h))
                          for k, a, b in (("none", 0, 0), ("SW", 1, 0),
                                          ("WH", 0, 1), ("both", 1, 1))}
    return out


def pairs(y, fold, match=None):
    i, j = np.where((y[:, None] == 1) & (y[None, :] == -1))
    same = fold[i] == fold[j]
    if match is not None:
        same &= match[i] == match[j]
    return i[same], j[same]


def wins(scores, i, j):
    d = scores[i]-scores[j]
    return (d > 1e-12).astype(float)+.5*(np.abs(d) <= 1e-12)


def ranking(scores, y, fold, match=None):
    i, j = pairs(y, fold, match)
    result = wins(scores, i, j)
    return dict(pairs=len(i), positive=len(set(i)), negative=len(set(j)),
                folds=np.bincount(fold[i], minlength=4).tolist(),
                auc=result.mean(0).tolist() if len(i) else None,
                ties=(result == .5).sum(0).tolist())


def weighted(draws, i, j, delta):
    """Resampling question clusters induces product weights on paired comparisons."""
    w = draws[:, i] * draws[:, j]
    total = w.sum(1)
    valid = total > 0
    return (w[valid] @ delta) / total[valid, None]


def bootstrap(scores, y, fold, prompt):
    i, j = pairs(y[:, 2], fold, y[:, 0])
    z = wins(scores[..., 2], i, j)
    delta = z[:, :2]-z[:, 3:4]
    inv = np.unique(prompt, return_inverse=True)[1]
    count = int(inv.max())+1
    rng = np.random.default_rng(SEED)
    trials = []
    for _ in range(DRAWS//100):
        m = rng.multinomial(count, np.full(count, 1/count), size=100)
        trials.append(weighted(m[:, inv], i, j, delta))
    x = np.concatenate(trials)
    return dict(draws=DRAWS, valid=len(x), clusters=count,
                delta=delta.mean(0).tolist() if len(i) else None,
                ci=np.percentile(x, [2.5, 97.5], axis=0).T.tolist() if len(x) else None)


def xor_contrast(score, y):
    blocks = cells(y)
    if not all(u.any() for u in blocks.values()):
        return None
    a, b, c, d = [score[u].mean(0) for u in blocks.values()]
    return ((b+c-a-d)/2).tolist()


def decisions(scores, y):
    s, _, h, d = y.T
    pred = sign(scores)
    right = pred == y[:, None, :]
    joint = right[..., 0] & right[..., 2]
    combo = -pred[..., 0]*pred[..., 2] == d[:, None]
    cancelled = (pred[..., 0] == -s[:, None]) & (pred[..., 2] == -h[:, None])
    require(np.array_equal(joint | cancelled, combo), "cancellation")
    tests = dict(direct=right[..., 3], composed=combo, joint=joint, cancelled=cancelled)
    blocks = cells(y)
    means = {}
    for k, mask in tests.items():
        means[k] = (np.mean([mask[u].mean(0) for u in blocks.values()], axis=0).tolist()
                    if all(u.any() for u in blocks.values()) else None)
    return dict(correct=right.sum(0).tolist(), positive=(pred > 0).sum(0).tolist(),
                ties=(pred == 0).sum(0).tolist(), two_orders=right[:, :2].all(1).sum(0).tolist(),
                cell_macro=means,
                counts={k: {name: mask[u].sum(0).tolist() for name, mask in tests.items()}
                        for k, u in blocks.items()})


def layer(scores, prior, y, fold, prompt):
    tasks = {name: (i, None) for i, name in enumerate(TARGETS)}
    tasks.update(H_given_S=(2, y[:, 0]), S_given_H=(0, y[:, 2]), H_given_prompt=(2, prompt))
    ranks = {k: ranking(scores[..., i], y[:, i], fold, group)
             for k, (i, group) in tasks.items()}
    return dict(rank=ranks, raw=decisions(scores, y), centered=decisions(scores-prior[:, None], y),
                interaction=[xor_contrast(scores[fold == f, :, 3], y[fold == f]) for f in FOLDS])


def gate(geo, models):
    supported = all(geo["strict"][k]["prompts"] >= 5 for k in CELLS)
    ok = {}
    for model, record in models.items():
        auc = record["late"]["rank"]["H_given_S"]["auc"]
        ci = record["paired"]["ci"]
        ok[model] = bool(auc and ci and min(auc[:2]) > .5 and min(c[0] for c in ci) > 0)
    return dict(supported=supported, models=ok, passed=supported and all(ok.values()))
