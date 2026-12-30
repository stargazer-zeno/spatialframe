"""MQ165 group comparisons and fixed readouts for the lock and score scripts.

All inputs are prior model observations or blind grouping fields. No QA keys.
"""
import numpy as np
from mq77_policy import sign, require, order

SEED, DRAWS = 20261230, 10_000
KEYS = ("V", "W", "T", "V-W", "V-T")
ARMS = ("L", "E", "X", "N", "R")


def signals(raw, h, a):
    """Colors follow screen positions. Word tokens keep their orientation."""
    n = len(h)
    require(h.shape == a.shape == (n,) and np.isin([h, a], (-1, 1)).all(), "orientation")
    colors, words, masses = {}, {}, {}
    for k in ARMS:
        z = np.asarray(raw[k], float)
        require(z.shape == (n, 2, 10), "two views and ten recorded scores")
        colors[k] = order(z)
        words[k] = np.logaddexp(z[:, :, 4], z[:, :, 5])-np.logaddexp(z[:, :, 2], z[:, :, 3])
        masses[k] = np.logaddexp.reduce(z[:, :, 2:6], 2)-np.logaddexp.reduce(z[:, :, 6:], 2)
    d = {k: x.mean(1) for k, x in colors.items()}
    w = {k: x.mean(1) for k, x in words.items()}
    v = h*(d["E"]-d["X"])/2
    placebo = a*(d["N"]-d["R"])/2
    t = h*d["L"]
    paired = h*(d["E"]+d["X"])/2
    odd = (w["E"]-w["X"])/2
    names = h*(d["N"]+d["R"])/2
    alias = h*a*(w["N"]-w["R"])/2
    votes = dict(B=paired, Z=odd, plus=paired+odd, minus=paired-odd,
                 even=paired+(w["E"]+w["X"])/2, M=names, alias=names+alias,
                 E=h*d["E"], N=h*d["N"])
    repeat = dict(V=h[:, None]*(colors["E"]-colors["X"])/2,
                  W=a[:, None]*(colors["N"]-colors["R"])/2,
                  T=h[:, None]*colors["L"])
    return np.column_stack((v, placebo, t)), repeat, votes, masses


def blocks(topic, h, screen, alpha=None):
    """Group exact text/noun, wrist order and current marker choice, then optional name."""
    fields = [topic, h, screen] + ([] if alpha is None else [alpha])
    require(all(v.ndim == 1 and v.shape == topic.shape for v in fields)
            and np.isin(fields[1:], [-1, 1]).all(), "matching keys")
    groups = {}
    for i, key in enumerate(zip(*fields)):
        groups.setdefault(key, []).append(i)
    return [np.asarray(ix) for ix in groups.values() if len(ix) > 1]


def pairs(ix):
    i, j = np.triu_indices(len(ix), 1)
    return ix[i], ix[j]


def coverage(cells, source, cluster):
    n, k = len(source), sum(map(len, cells))
    used = np.concatenate(cells) if cells else np.array([], int)
    require(len(set(used)) == k and source.shape == cluster.shape, "shared row across cells")
    out = dict(dual=n, cells=len(cells), rows=k, unmatched=n-k, pairs=0, same_source=0,
               same_cluster=0, sizes=sorted(map(len, cells)))
    for ix in cells:
        i, j = pairs(ix)
        out["pairs"] += len(i)
        out["same_source"] += int(sum(source[i] == source[j]))
        out["same_cluster"] += int(sum(cluster[i] == cluster[j]))
    return out


def pair_values(x, i, j):
    """No tie deletion, including in a constant group."""
    return sign(x[i]-x[j])


def columns(x):
    return np.concatenate((x, x[..., :1]-x[..., 1:]), -1)


def named(x):
    return {k: float(v) for k, v in zip(KEYS, x, strict=True)}


def comparisons(d, signals, cells, topic, stream, draws=DRAWS):
    require(d.shape == topic.shape == (len(d),) and signals.shape == (len(d), 3)
            and draws > 0 and np.isfinite(d).all() and np.isfinite(signals).all(), "scores")
    if not cells:
        return None
    rng = np.random.default_rng([SEED, stream, 0])
    perm = np.zeros((draws, 3))
    obs, tags = [], []
    pooled = np.zeros((3, 3), int)
    for ix in cells:
        require(len(ix) > 1 and len(set(topic[ix])) == 1, "mixed or empty topic")
        tags.append(topic[ix[0]])
        u, v = pairs(np.arange(len(ix)))
        i, j = ix[u], ix[v]
        q = pair_values(signals, i, j)
        prod = pair_values(d, i, j)[:, None]*q
        pooled += np.stack([(prod == x).sum(0) for x in (1, -1, 0)], 1)
        obs.append(prod.mean(0))
        # Each image is shuffled once in its cell. Its shared pairs remain dependent.
        sh = rng.permuted(np.broadcast_to(d[ix], (draws, len(ix))), axis=1)
        perm += sign(sh[:, u]-sh[:, v]).astype(float) @ q / len(u)
    obs = columns(np.array(obs))
    value = obs.mean(0)
    perm /= len(cells)
    pr = {}
    for j, k in enumerate(KEYS[:3]):
        col = perm[:, j]
        pr[k] = dict(mean=float(col.mean()), interval=np.percentile(col, [2.5, 97.5]).tolist(),
                     upper=float((1+sum(col >= value[j]-1e-12))/(draws+1)))
    ids, groups = np.unique(tags, return_inverse=True)
    weights = np.eye(len(ids), dtype=int)[groups].T
    sums, counts = weights @ obs, weights.sum(1)
    removal = None
    if len(ids) > 1:
        leave = (obs.sum(0)-sums)/(len(cells)-counts[:, None])
        removal = {k: dict(low=float(x.min()), high=float(x.max()), positive=int(sum(x > 1e-12)),
                           negative=int(sum(x < -1e-12))) for k, x in zip(KEYS, leave.T)}
    rand = np.random.default_rng([SEED, stream, 1])
    chosen = rand.integers(len(ids), size=(draws, len(ids)))
    boot = sums[chosen].sum(1)/counts[chosen].sum(1)[:, None]
    return dict(score=named(value), units=len(obs), topics=len(ids), deletion=removal,
                positive_cells=named((obs > 1e-12).sum(0)),
                negative_cells=named((obs < -1e-12).sum(0)),
                interval={k: np.percentile(z, [2.5, 97.5]).tolist() for k, z in zip(KEYS, boot.T)},
                null=pr, pairs={k: x.tolist() for k, x in zip(KEYS, pooled)})


def describe(d, signal, repeats, cells):
    """Report full-panel association separately from the matched comparison."""
    i, j = pairs(np.arange(len(d)))
    all_rows = (pair_values(d.mean(1), i, j)[:, None]*pair_values(signal, i, j)).mean(0)
    views = {}
    for k, x in dict(D=d, **repeats).items():
        vals = [np.prod(pair_values(x, *pairs(cell)), axis=1).mean() for cell in cells]
        views[k] = dict(same_sign=int(sum(sign(x[:, 0]) == sign(x[:, 1]))),
                        cell_order=float(np.mean(vals)) if vals else None,
                        median_abs=float(np.median(abs(x.mean(1)))))
    return dict(unmatched_design=named(columns(all_rows)), repeat=views)
