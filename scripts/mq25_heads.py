"""First-level MQ25 ridge heads and frozen-factor controls for mq25_fit.

All routines take only their training slice or unlabelled evaluation vectors.
Views are separate queries. A single feature vector suffices for deployment.
"""
import numpy as np

from mq16_fit import require
from mq25_data import SEED

DRAWS = 99
TAGS = ("s", "hand", "same", "q", "plus", "minus", "u", "v")


def affine(x, values, odd=False):
    """Multi-output version of the MQ16 two-view ridge with a free intercept."""
    n, count, d = x.shape
    require(count == 2 and len(values) == n and n > 1, "training alignment")
    rows = x.mean(1)
    center = rows.mean(0)
    reg = 2 * np.sum((rows-center)**2)/n
    require(reg > 0 and np.isfinite(reg), "joint scale")
    z = x.reshape(2*n, d)-center
    target = np.repeat(values, 2, axis=0).astype(float)
    if odd:
        target[1::2] *= -1
    bias = target.mean(0)
    k = z @ z.T
    k.flat[::len(k)+1] += reg
    w = z.T @ np.linalg.solve(k, target-bias)
    return np.vstack((w, bias-center @ w))


def apply(query, head):
    return query @ head[:-1]+head[-1]


def polynomial(x, y, query):
    """Only the y-supervised quadratic control. Center after expansion as well."""
    center = x.mean(1).mean(0)
    scale = np.sqrt(np.sum((x.mean(1)-center)**2)/len(x))
    z = (x.reshape(2*len(x), -1)-center)/scale
    k = z @ z.T
    k = 2*k+k*k
    m = k.mean(0)
    k = k-m[None, :]-m[:, None]+m.mean()
    k.flat[::len(k)+1] += 2.
    weights = np.linalg.solve(k, np.repeat(y-y.mean(), 2))
    u = ((query-center)/scale) @ z.T
    u = 2*u+u*u
    return (u-m-u.mean(-1, keepdims=True)+m.mean()) @ weights + y.mean()


def reshuffle(ab, group, draws=DRAWS):
    """Condition on teacher side, never on the QA answer."""
    t = ab[:, 0]*ab[:, 1]
    require(np.isin(ab, [-1, 1]).all(), "nonbinary auxiliary value")
    rng = np.random.default_rng([SEED, *group])
    result = np.broadcast_to(ab, (draws+1, *ab.shape)).copy()
    for sign in (-1, 1):
        left = np.flatnonzero(t == sign)
        for i in range(1, draws+1):
            result[i, left] = ab[rng.permutation(left)]
    require(np.all(result[:, :, 0]*result[:, :, 1] == t), "composition changed")
    return result


def decompose(weights, ab):
    """Terms recoverable from t alone, plus the exact conditional permutation mean."""
    t = ab[:, 0]*ab[:, 1]
    pieces = []
    expected = np.zeros(weights.shape[:-1])
    for r in (1, -1):
        ids = t == r
        h = weights[..., ids]
        n = int(ids.sum())
        d = np.sum(h*h, axis=-1)
        rho = (float(ab[ids, 0].sum())**2-n)/(n*(n-1)) if n > 1 else 0.
        expected += r*(d+rho*(h.sum(-1)**2-d))
        pieces.append(d)
    return pieces[0], pieces[1], expected


def first_layer(x, y, hand, tags, group):
    """Train the three answer maps and the common linear smoother for teachers."""
    covered = tags[:, 0] != 0
    require(not (covered & ~hand).any() and np.array_equal(covered, tags[:, 1] != 0),
            "auxiliary outside hand cohort")
    sup = np.column_stack([affine(x[mask], y[mask, None])[:, 0]
                           for mask in (np.ones(len(x), bool), hand, covered)])
    smooth = affine(x[covered], np.eye(int(covered.sum())))
    factors = reshuffle(tags[covered], group)
    return dict(supervised=sup, smooth=smooth, factors=factors)


def project(query, heads):
    """No per-query teacher data or other rows contribute to a prediction."""
    sup = apply(query, heads["supervised"])
    h = apply(query, heads["smooth"])
    require(np.allclose(h.sum(-1), 1., atol=1e-10, rtol=0), "intercept drift")
    ab = heads["factors"]
    a = ab[0, :, 0]
    b = ab[0, :, 1]
    q = h @ (a*b)
    p, m, expected = decompose(h, ab[0])
    u, v = [h @ ab[:, :, j].T for j in (0, 1)]
    shared = np.concatenate([sup, np.stack((q, p, m), axis=-1)], axis=-1)
    return shared, np.stack((u, v), axis=-1), expected


def diagnostics(x, tags, rolled, text, query, query_text):
    """Extra probes: orientation change, no image and removed training prevalence."""
    use = tags[:, 0] != 0
    a = tags[use].astype(float)
    roll = np.stack([x[use, 0], rolled[use]], axis=1)
    odd = affine(roll, a, odd=True)
    noimage = affine(np.repeat(text[use, None, :], 2, axis=1), a)
    centered = affine(x[use], a-a.mean(0))
    return dict(roll=apply(query, odd), centered=apply(query, centered),
                text=np.repeat(apply(query_text, noimage)[:, None, :], 2, axis=1))
