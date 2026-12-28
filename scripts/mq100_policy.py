"""Full-feedback stop/request policy and fixed-list statistics for MQ100.

Used by mq100_pose.py. fit() takes both logged outcomes only on the source.
route() has access to the current first-pass scores and order alone.
"""
import numpy as np

SEED = 20261228
LEARN = ("benefit", "error")
RULES = LEARN + ("uncertain", "random")
STARTS = ("hash", "left", "right")


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def vote(x):
    return np.where(abs(x) <= 1e-12, 0, np.sign(x)).astype(int)


def features(z, direction):
    """The direction is +1 when B means anatomical right, -1 otherwise."""
    check(z.shape == (len(direction), 10) and direction.shape == (len(z),)
          and np.isfinite(z).all() and np.isin(direction, [-1, 1]).all(), "first response")
    b = z[:, 1]-z[:, 0]
    letter, left, right, red, blue = np.logaddexp(z[:, ::2], z[:, 1::2]).T
    side = right-left
    x = np.column_stack((b, side, abs(b), abs(side), letter-np.logaddexp(left, right),
                         letter-np.logaddexp(red, blue), direction, direction*b, direction*b*side))
    check(np.isfinite(x).all(), "features")
    return x


def design(x, mean, scale):
    return np.column_stack((np.ones(len(x)), (x-mean)/scale))


def solve(x, target):
    """Ridge logistic regression with a total weight of one per training image."""
    check(len(x) == len(target) and len(x) % 4 == 0 and np.isfinite(x).all()
          and np.isin(target, [0, .5, 1]).all() and 0 < target.mean() < 1, "training target")
    reg = np.eye(x.shape[1])
    reg[0, 0] = 0
    w = np.zeros(x.shape[1])

    def loss(v):
        z = x @ v
        return (np.logaddexp(0., z)-target*z).sum()/4 + v @ reg @ v/2

    for iteration in range(60):
        p = np.exp(-np.logaddexp(0., -(x @ w)))
        grad = x.T @ (p-target)/4 + reg @ w
        err = float(max(abs(grad)))
        if err < 1e-8:
            return dict(weights=w.tolist(), steps=iteration, max_grad=err, objective=float(loss(w)))
        h = (x.T*(p*(1-p)/4)) @ x + reg
        step = np.linalg.solve(h, grad)
        for _ in range(40):
            if loss(w-step) <= loss(w) - 1e-4*(grad @ step) + 1e-13:
                w -= step
                break
            step /= 2
        else:
            raise RuntimeError("line search")
    raise RuntimeError("no convergence")


def targets(stop, request, y):
    check(stop.shape == request.shape == y.shape and np.isin(y, [-1, 1]).all()
          and np.isin([stop, request], [-1, 0, 1]).all(), "branch labels")
    miss = (stop != y).astype(float)
    return dict(benefit=(miss+(request == y))/2, error=miss)


def fit(source, y):
    check(set(source) == {"q4", "q8"}, "two training backbones")
    xs, ys = [], []
    for scores, request in source.values():
        check(scores.shape == (len(y), 2, 10), "training support")
        for i in range(2):
            x = features(scores[:, i], np.full(len(y), 1-2*i))
            xs.append(x)
            ys.append(targets(vote(x[:, 7]), request, y))
    x = np.vstack(xs)
    mean, scale = x.mean(0), x.std(0)
    scale[scale == 0] = 1.
    d = design(x, mean, scale)
    heads = {k:solve(d, np.concatenate([row[k] for row in ys])) for k in LEARN}
    return dict(images=len(y), rows=len(x), mean=mean.tolist(), scale=scale.tolist(), heads=heads)


def top_half(scores):
    n = len(scores)
    check(n > 0 and n % 2 == 0 and scores.shape == (n,)
          and np.isfinite(scores).all(), "even, finite batch")
    tie = np.random.default_rng(SEED).permutation(n)
    selected = np.zeros(n, bool)
    selected[np.lexsort((tie, -scores))[:n//2]] = True
    return selected


def route(first, direction, model):
    x = features(first, direction)
    d = design(x, np.array(model["mean"]), np.array(model["scale"]))
    scores = {k:d @ v["weights"] for k, v in model["heads"].items()}
    scores.update(uncertain=-x[:, 2], random=np.zeros(len(x)))
    return dict(stop=vote(x[:, 7]), **{k:top_half(scores[k]) for k in RULES})


def schedule(logits, first, model):
    n = len(logits)
    check(logits.shape == (n, 2, 10) and first.shape == (n,) and np.isin(first, [0, 1]).all(),
          "schedule")
    return route(logits[np.arange(n), first], 1-2*first, model)


def usage(state, ask):
    """All requests consume a slot. A failed tool needs only the unseen direct order."""
    check(state.shape == ask.shape and ask.dtype == bool and np.isin(state, [0, 1, 2]).all(),
          "costs")
    back, single, pair = map(int, np.bincount(state[ask], minlength=3))
    return dict(pose=int(ask.sum()), pair=pair, single=single, fallback=back,
                inputs=len(ask)+2*pair+back, reserved=len(ask)+2*int(ask.sum()))


def contrast(p, ref, y, group):
    diff = (p == y).astype(int)-(ref == y)
    names, inv = np.unique(group, return_inverse=True)
    n = len(names)
    check(len(y) == len(group) and n > 1, "groups")
    draws = np.random.default_rng(SEED).integers(n, size=(10000, n))
    net, size = np.bincount(inv, weights=diff), np.bincount(inv)
    low, high = np.percentile(100*net[draws].sum(1)/size[draws].sum(1), [2.5, 97.5])
    return dict(net=int(diff.sum()), gain=int((diff > 0).sum()), harm=int((diff < 0).sum()),
                pp=round(float(100*diff.mean()), 4), ci=[round(float(v), 4) for v in (low, high)],
                positive=bool(low > 0))


def evaluate(routes, state, request, direct, y, group):
    stop = routes["stop"]
    n = len(y)
    check(n % 2 == 0 and y.shape == stop.shape == request.shape == direct.shape == (n,)
          and np.isin(y, [-1, 1]).all() and np.isin([stop, request, direct], [-1, 0, 1]).all()
          and np.array_equal(request[state == 0], direct[state == 0]), "branch alignment")
    delta = (request == y).astype(int)-(stop == y)
    s = int((stop == y).sum())
    outputs, panels = {}, {}
    for k in RULES:
        ask = routes[k]
        check(int(ask.sum()) == n//2, "quota")
        p = outputs[k] = np.where(ask, request, stop)
        panels[k] = dict(correct=int((p == y).sum()), ties=int((p == 0).sum()),
                         gain=int((delta[ask] > 0).sum()), harm=int((delta[ask] < 0).sum()),
                         unchanged=int((delta[ask] == 0).sum()), cost=usage(state, ask))
    comparisons = {k:contrast(outputs["benefit"], outputs[k], y, group) for k in RULES[1:]}
    all_p = usage(state, np.ones(n, bool))
    full = dict(correct=int((request == y).sum()), pose=n,
                inputs=2*(all_p["pair"]+all_p["fallback"]), ties=int((request == 0).sum()))
    return dict(n=n, groups=len(set(group)), stop=s, stop_ties=int((stop == 0).sum()),
                full_E=full, direct_two=int((direct == y).sum()), direct_ties=int((direct == 0).sum()),
                all_gain=int((delta > 0).sum()), all_harm=int((delta < 0).sum()),
                uniform_expected=(s+full["correct"])/2,
                oracle=s+int(np.sort(delta)[n//2:].sum()), policies=panels, comparisons=comparisons)


def gate(panels):
    tests = {}
    for k in ("q4", "q8", "iv"):
        tests[k] = {}
        for ref in ("error", "uncertain"):
            v = [panels[k][s]["comparisons"][ref] for s in STARTS]
            tests[k][ref] = (v[0]["net"] >= 0 if k == "iv" else
                             v[0]["net"] >= 5 and v[0]["positive"]
                             and min(i["net"] for i in v[1:]) >= 0)
    return dict(passed=all(all(v.values()) for v in tests.values()), checks=tests)
