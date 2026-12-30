"""MQ166 preference learning on paired observations. Used by lock and reference.

No answer loading here. Both columns of each modality must be body-right oriented.
"""
import numpy as np
from mq77_policy import require

SEED, DRAWS, EPS = 20261230, 1000, 1e-12
STATIC = ("Full", "all", "larger", "prior", "level", "weak", "quota", "random")
SIM = ("uniform", "shuffle", "side")


def features(mark, direct):
    require(mark.shape == direct.shape == (len(mark), 2) and
            np.isfinite([mark, direct]).all(), "two oriented views")
    def read(x):
        return abs(x.mean(1)), abs((x[:, 0]-x[:, 1])/2)
    return np.column_stack((*read(mark), *read(direct)))


def solve(x, y, test):
    """One fit or multiple randomized targets sharing training statistics."""
    require(x.ndim == test.ndim == y.ndim == 2 and len(x) == len(y) > 0
            and x.shape[1] == test.shape[1] and np.isin(y, [-1, 1]).all()
            and np.isfinite(x).all() and np.isfinite(test).all(), "fit inputs")
    center, scale = x.mean(0), x.std(0)
    live = x.max(0) != x.min(0)
    scale[~live] = 0
    def standard(z):
        return np.divide(z-center, scale, where=live, out=np.zeros(z.shape, float))
    a = standard(x)
    b = y.mean(0)
    beta = np.linalg.solve(a.T @ a+np.eye(a.shape[1]), a.T @ (y-b))
    scores = standard(test) @ beta + b
    return scores, dict(center=center, scale=scale, intercept=b, weights=beta)


def shuffled(t, d, fold, kind, rng, draws):
    """Share each permutation between shuffle(T*D) and shuffle(T)*D."""
    require(t.shape == d.shape == fold.shape == kind.shape == (len(t),)
            and np.isin([t, d], [-1, 1]).all() and draws > 0, "teachers")
    donors = np.tile(np.arange(len(t)), (draws, 1))
    for f, k in sorted(set(zip(fold, kind))):
        cols = np.flatnonzero((fold == f) & (kind == k))
        donors[:, cols] = rng.permuted(donors[:, cols], axis=1)
    return donors, (t*d)[donors].T, (t[donors]*d).T


def split(z, f):
    tr = np.flatnonzero(z["teach"] & (z["fold"] != f))
    te = np.flatnonzero(z["test"] & (z["fold"] == f))
    require(len(tr) and len(te) and not np.any(z["teach"] & z["test"]), "split")
    for k in ("group", "prompt", "source", "sha"):
        require(set(z[k][tr]).isdisjoint(z[k][te]), "shared "+k)
    return tr, te


def blind(z, stream, draws=DRAWS):
    base, d = z["base"], z["d"]
    answers = {k: base.copy() for k in STATIC}
    actions = {k: np.zeros((draws, len(base)), bool) for k in SIM}
    details, metadata = {}, []
    x = features(z["mark"], z["direct"])
    for f in range(4):
        tr, te = split(z, f)
        t = z["tool"][tr]
        weak = t*d[tr]
        rng = np.random.default_rng([SEED, stream, f, 0])
        donors, shuffled_y, shuffled_side = shuffled(t, d[tr], z["fold"][tr], z["kind"][tr],
                                                     rng, draws)
        y = np.column_stack((weak, shuffled_y, shuffled_side))
        fit, params = solve(x[tr], y, x[te])
        level, reduced = solve(x[tr, ::2], weak[:, None], x[te, ::2])
        for key, values in (("full", params), ("level", reduced)):
            for name, a in values.items():
                details[f"{key}_{f}_{name}"] = a
        details.update({f"tr_{f}": tr, f"te_{f}": te, f"donor_{f}": donors,
                        f"score_{f}": fit[:, 0], f"strength_{f}": level[:, 0]})
        use = fit[:, 0] > EPS
        k = int(sum(use))
        margin = x[te, 2]-x[te, 0]
        quota = np.zeros(len(te), bool)
        quota[np.argsort(-margin, kind="stable")[:k]] = True
        random = np.random.default_rng([SEED, stream, f, 1])
        uniform = random.permuted(np.broadcast_to(np.arange(len(te)) < k, (draws, len(te))),
                                  axis=1)
        actions["uniform"][:, te] = uniform
        actions["shuffle"][:, te] = fit[:, 1:1+draws].T > EPS
        actions["side"][:, te] = fit[:, 1+draws:].T > EPS
        choices = dict(all=True, larger=margin > EPS, prior=weak.mean() > EPS,
                       level=level[:, 0] > EPS, weak=use, quota=quota, random=uniform[0])
        for name, choose in choices.items():
            answers[name][te] = np.where(choose, d[te], base[te])
        metadata.append(dict(fold=f, train=len(tr), target=len(te), prefer_d=int(sum(weak > 0)),
                             switched=k, fixed=float(np.mean(donors == np.arange(len(tr))))))
    require(not any((v[:, ~z["test"]]).any() for v in actions.values()), "unexpected switch")
    return answers, actions, details, metadata
