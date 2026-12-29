"""Fit shared-evidence adoption rules for mq150_run from paired training traces.

No question metadata or partner output is needed to apply the fitted heads.
The second dimension indexes independent backbones, the last indexes orders.
"""
import numpy as np

from mq77_policy import require, sign


def options(z):
    a, x = z["A"], z["X"]
    change = z["active"][:, None] & (a*x == -1)
    k = np.where(change, x, a)
    return k, change


def features(z):
    columns = []
    for v in (z["raw"], z["marked"]):
        columns.extend((np.arcsinh(v.mean(-1)*z["A"]), np.arcsinh(abs(v[..., 0]-v[..., 1])),
                        sign(v[..., 0]) == sign(v[..., 1])))
    columns.append(np.broadcast_to(z["pair"][:, None], z["A"].shape))
    return np.stack(columns, axis=-1)


def credits(k, a, y, weight):
    """Exact change averaged over both action orders of the two backbones."""
    require(k.shape == a.shape == (len(y), 2) and np.isin(y, (-1, 1)).all(), "credit inputs")

    def utility(p):
        hits = p == y[:, None]
        return hits.sum(1) + weight*hits.any(1)

    left = utility(np.column_stack((a[:, 0], k[:, 1])))
    right = utility(np.column_stack((k[:, 0], a[:, 1])))
    total = utility(a)-utility(k)
    return .5*np.column_stack((total+left-right, total+right-left))


def solve(x, y, weights):
    """Deterministic penalized logit, trained and standardized on conflicts."""
    require(len(x) > 1 and set(y) == {0, 1} and (weights > 0).all(), "class support")
    mu, sd = x.mean(0), x.std(0)
    sd = np.where(sd > 0, sd, 1.)
    design = np.column_stack((np.ones(len(x)), (x-mu)/sd))
    w = weights / weights.mean()
    beta = np.zeros(design.shape[1])
    penalty = np.diag(np.r_[0., np.ones(len(mu))])
    for _ in range(80):
        p = np.exp(-np.logaddexp(0., -design@beta))
        gradient = design.T@(w*(p-y)) + penalty@beta
        if np.max(abs(gradient)) < 1e-9:
            return dict(mean=mu.tolist(), scale=sd.tolist(), beta=beta.tolist())
        hessian = design.T@((w*p*(1.-p))[:, None]*design) + penalty
        beta -= np.linalg.solve(hessian, gradient)
    raise ValueError("nonconvergence")


def fit(z, y):
    k, mask = options(z)
    x = features(z)[mask]
    individual = credits(k, z["A"], y, 0)[mask]
    joint = credits(k, z["A"], y, 1)[mask]
    require(np.all(abs(individual) == 1) and np.all(joint*individual > 0), "binary switch")
    target = (individual > 0).astype(int)
    w = abs(joint)
    average = np.array([w[target == v].mean() for v in (0, 1)])
    heads = {name: solve(x, target, values) for name, values in
             (("I", abs(individual)), ("G", w), ("B", average[target]))}
    detail = {str(t): {str(val): int(sum((target == t) & (w == val))) for val in (1, 1.5, 2)}
              for t in (0, 1)}
    return dict(heads=heads, support=detail)


def apply(z, fitted):
    k, mask = options(z)
    out = {name: z[name] for name in ("D", "X", "A")}
    out["K"] = k
    oppose = (sign(z["marked"]) == -z["A"][..., None]).all(-1)
    out["C"] = np.where(mask & oppose, k, z["A"])
    x = features(z)
    for name, state in fitted["heads"].items():
        beta = np.asarray(state["beta"])
        score = ((x-state["mean"])/state["scale"])@beta[1:] + beta[0]
        require(np.isfinite(score).all(), "invalid adoption score")
        out[name] = np.where(mask & (score < 0), k, z["A"])
    return out


def subset(z, ix):
    return {key: value[ix] for key, value in z.items()}


def cross_fit(z, y):
    """One out-of-fold decision for every training question, including ties."""
    response, states = {}, {}
    covered = np.zeros(len(y), int)
    for fold in np.unique(z["fold"]):
        test = z["fold"] == fold
        require(set(z["group"][test]).isdisjoint(z["group"][~test]), "cross-fold group")
        fitted = fit(subset(z, ~test), y[~test])
        states[str(fold)] = fitted
        for name, answer in apply(subset(z, test), fitted).items():
            response.setdefault(name, np.zeros_like(z["A"]))[test] = answer
        covered[test] += 1
    require((covered == 1).all(), "fold omission")
    return response, states
