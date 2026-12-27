"""Question kernels and grouped regressions for mq93_fit.

Only training-fold targets are passed to the solver. Columns are never
selected by answer. Positive values represent the person's anatomical right.
"""
import re
import numpy as np

from mq16_fit import require
from mq93_prepare import THRESHOLDS

SEED = 20261227
TRAINED = ("I", "S", "A", "B", "G", "Q", "U", "V", "O")
SPECIAL = ("V", "O", "Z")
OUTPUTS = TRAINED+("Z", "F", "T")


def grams(s):
    words = re.findall("[a-z0-9]+", s.lower())
    text = " ".join(words)
    tokens = set(words) | {a+" "+b for a, b in zip(words, words[1:])}
    chars = {text[j:j+k] for k in (3, 4, 5) for j in range(len(text)-k+1)}
    require(tokens and chars, "empty question")
    return tokens, chars


def cosine(records):
    """Sum outer products over postings. The basis is fixed, with no learned IDF."""
    postings = {}
    sizes = np.sqrt(np.array([len(v) for v in records], float))
    for j, keys in enumerate(records):
        for k in keys:
            postings.setdefault(k, []).append(j)
    out = np.zeros((len(records),)*2)
    for ids in postings.values():
        out[np.ix_(ids, ids)] += 1
    return out/np.outer(sizes, sizes)


def lexical(text):
    words, chars = zip(*(grams(t) for t in text))
    return (cosine(words)+cosine(chars))/2


def shuffle(fold, part, text, group):
    """A bijection in each fold and limb excluding identical stems and sources."""
    rng = np.random.default_rng(SEED)
    order = np.full(len(fold), -1, dtype=int)
    for k in sorted(set(fold)):
        for p in sorted(set(part)):
            use = np.flatnonzero((fold == k) & (part == p))
            if not len(use):
                continue
            require(2*max(np.unique(group[use], return_counts=True)[1]) <= len(use),
                    "no valid permutation")
            for _ in range(10000):
                new = rng.permutation(use)
                if (group[new] != group[use]).all() and (text[new] != text[use]).all():
                    order[use] = new
                    break
            else:
                raise ValueError("permutation limit")
    np.testing.assert_array_equal(np.sort(order), np.arange(len(order)))
    return order


def geometry(delta, h):
    require(delta.shape == (len(h), 7) and np.isfinite(delta).all() and
            np.isin(h, (-1, 1)).all(), "measurements")
    return h[:, None]*np.tanh(delta/(2*THRESHOLDS))/np.sqrt(7.)


def normalized(cache, fit):
    centered = cache-cache[fit].mean(0)
    lens = np.linalg.norm(centered, axis=1)
    require(np.isfinite(lens).all() and min(lens) > 1e-12, "constant representation")
    return centered/lens[:, None]


def solve(kernel, motion, y):
    """Profile out the unpenalized action coefficient, solve the dual system."""
    n = len(y)
    require(kernel.shape == (n, n) and np.isin(y, (-1, 1)).all(), "fit dimensions")
    system = kernel+np.eye(n)
    if motion is None:
        return 0., np.linalg.solve(system, y)
    require(motion.shape == (n,) and np.isfinite(motion).all(), "action")
    v, w = np.linalg.solve(system, np.column_stack((y, motion))).T
    denom = float(motion @ w)
    require(denom > 1e-12, "degenerate action")
    slope = float(motion @ v)/denom
    return slope, v-slope*w


def kernels(text, geom, order):
    return dict(I=text*geom, U=text*geom, S=text[np.ix_(order, order)]*geom,
                A=geom+text, B=geom, G=geom, Q=text)


def crossfit(text, z, m, h, fold, order, valid, cache, y):
    """Fold-local fits, including a test-only change of question in the I readout."""
    geom = z @ z.T
    base = kernels(text, geom, order)
    score = {k: np.full(len(y), np.nan) for k in OUTPUTS}
    records = {}
    for f in range(4):
        held = fold == f
        mask = valid & ~held
        q = normalized(cache, mask)
        deep = q @ q.T
        for k, g in dict(**base, V=deep*geom, O=deep).items():
            support = valid if k in SPECIAL else np.ones(len(y), bool)
            train, test = np.flatnonzero(~held & support), np.flatnonzero(held & support)
            slope, alpha = solve(g[np.ix_(train, train)], None if k in "GQUO" else m[train], y[train])
            score[k][test] = slope*m[test]+g[np.ix_(test, train)] @ alpha
            records[k+str(f)] = np.r_[slope, alpha]
            if k == "I":
                other = text[np.ix_(order[test], train)]*geom[np.ix_(test, train)]
                score["T"][test] = slope*m[test]+other @ alpha
                score["F"][test] = -h[test]*score[k][test]
        score["Z"][held & valid] = y[mask].mean()
    for k, value in score.items():
        if k in SPECIAL:
            value[~valid] = m[~valid]
        require(np.isfinite(value).all(), "invalid readout "+k)
    return score, records
