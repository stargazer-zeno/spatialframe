"""Fit and apply small pairwise preference models for mq151_run.

fit receives only training-fold references. Decisions use tool geometry alone.
MirrorQA uses a separate pre-read choice with a disjoint feature space.
"""
import numpy as np
from mq23_join import iou
from mq77_policy import require
from mq109_select import gap2


def available(x):
    return bool(x["hands"] and x["boxes"] and x["base"][1])


def options(x, mode):
    """Each tuple is an actual rectangle and a candidate hand slot."""
    base = tuple(x["base"])
    p, slot = base
    result = [base]
    for j, vote in enumerate(x["votes"]):
        if mode == "same":
            slots = [vote] if vote and vote == slot else []
        elif mode == "auto":
            slots = [vote] if vote else []
        elif mode in ("all", "fixed"):
            slots = [-1, 1] if x["hands"] and (mode == "all" or p == j) else []
            if mode == "all" and not slots and vote:
                slots = [vote]
        else:
            raise ValueError(mode)
        result.extend((j, s) for s in slots if (j, s) != base)
    return result


def link(hand, b):
    """Dimensionless contact features invariant to mirroring and common scale."""
    x, y, w, h = hand[0], hand[1], hand[2]-hand[0], hand[3]-hand[1]
    u, v, a, d = b[0], b[1], b[2]-b[0], b[3]-b[1]
    require(min(w, h, a, d) > 0, "invalid rectangle")
    intersection = max(0., min(x+w, u+a)-max(x, u))*max(0., min(y+h, v+d)-max(y, v))
    dx, dy = abs(x+w/2-u-a/2), abs(y+h/2-v-d/2)
    return np.array([np.log1p(gap2(hand, b)), np.log1p(gap2(b, hand)), intersection/(w*h),
                     intersection/(a*d), np.log1p(dx/(w+a)), np.log1p(dy/(h+d)),
                     np.log(a/w), np.log(d/h)])


def design(x):
    moves = options(x, "all")
    b, w = x["boxes"], x["scores"]
    rows = []
    for j, s in moves:
        hand, other = (x["hands"] if s == -1 else x["hands"][::-1])
        near, far = link(hand, b[j]), link(other, b[j])
        support = sum(c*iou(b[j], z) for z, c in zip(b, w, strict=True))
        rows.append(np.r_[w[j], support, w[j]/(1+gap2(hand, b[j])),
                          s == x["votes"][j], s == x["base"][1], j == x["base"][0],
                          near, far-near])
    mat = np.stack(rows)
    require(np.isfinite(mat).all(), "features")
    return moves, mat


def solve(diff, weights):
    """Ridge-regularized Bradley-Terry on positive minus negative features."""
    d = np.asarray(diff, float)
    w = np.asarray(weights, float)
    require(len(d) == len(w) > 0 and (w > 0).all() and np.isfinite(d).all(), "preferences")
    scale = np.sqrt(np.average(d**2, axis=0, weights=w))
    scale[scale < 1e-10] = 1.
    a = d/scale
    beta = np.zeros(a.shape[1])

    def loss(v):
        return w@np.logaddexp(0., -a@v) + .5*(v@v)

    for _ in range(80):
        p = np.exp(-np.logaddexp(0., a@beta))
        grad = beta - a.T@(w*p)
        if np.max(abs(grad)) < 1e-7:
            return (beta/scale).tolist()
        step = np.linalg.solve(np.eye(len(beta))+a.T@((w*p*(1-p))[:, None]*a), grad)
        for power in range(35):
            candidate = beta-step/(2**power)
            if loss(candidate) <= loss(beta)+1e-12:
                beta = candidate
                break
    raise ValueError("preference fit failed")


def preferences(x, ref):
    moves, a = design(x)
    groups = {k: [] for k in ("object", "hand", "joint", "within")}
    same = set(options(x, "same"))
    for i, (j, s) in enumerate(moves):
        good, hit = ref["overlap"][j] >= .5, s in ref["valid"]
        for k, (l, t) in enumerate(moves):
            if i == k:
                continue
            obj_loss, hand_loss = ref["overlap"][l] < .5, t not in ref["valid"]
            if good and obj_loss and moves[i] in same and moves[k] in same:
                groups["object"].append(a[i]-a[k])
            if hit and hand_loss:
                groups["hand"].append(a[i]-a[k])
                if j == l and good:
                    groups["within"].append(a[i]-a[k])
            if good and hit and (obj_loss or hand_loss):
                groups["joint"].append(a[i]-a[k])
    return groups


def fit(items, refs, train):
    bank = [preferences(items[i], refs[i]) for i in train if available(items[i])]
    heads, counts = {}, {}
    for key, names in {"S": ["object"], "J": ["joint"], "H": ["hand"],
                       "F": ["object", "within", "joint"]}.items():
        diff, weights = [], []
        for row in bank:
            groups = [row[n] for n in names if row[n]]
            for values in groups:
                diff.extend(values)
                weights.extend([1./(len(values)*len(groups))]*len(values))
        heads[key] = solve(diff, weights)
        counts[key] = dict(questions=int(round(sum(weights))), pairs=len(diff))
    return dict(heads=heads, counts=counts)


def decide(x, state):
    ans = dict(A=x["base"], W=x["w5"])
    first = x["votes"][0] if x["votes"] else 0
    ans["T"] = [0, first] if first else ans["A"]
    if not available(x):
        return dict(ans, **dict.fromkeys("SJHFR", x["base"]))
    moves, a = design(x)
    for k in "SJHFR":
        coef = state["heads"]["F" if k == "R" else k]
        allowed = options(x, {"S": "same", "R": "fixed"}.get(k, "all"))
        score = dict(zip(moves, a@coef, strict=True))
        ans[k] = list(max(allowed, key=score.get))
    return ans


def train(items, refs, external):
    """Use original person folds. No proxy from the transfer panels enters fit."""
    decisions, states = [None]*len(items), {}
    folds = np.asarray([r["fold"] for r in refs[:len(items)]])
    groups = np.asarray([r["group"] for r in refs[:len(items)]])
    require(len(set(zip(folds, groups))) == len(set(groups)) == 23 and len(set(folds)) == 4, "folds")
    for fold in sorted(set(folds)):
        state = fit(items, refs, np.flatnonzero(folds != fold))
        states[str(fold)] = state
        for i in np.flatnonzero(folds == fold):
            decisions[i] = decide(items[i], state)
    require(all(decisions), "missing predictions")
    final = fit(items, refs, range(len(items)))
    states["final"] = final
    other = {k: [decide(x, final) for x in panel] for k, panel in external.items()}
    return dict(visor=decisions, **other), states


def budget(z, arm):
    """Per-backbone resource cap relative to Full using the MQ138 ledger."""
    costs = z["cost_"+arm]
    cap = z["cost_Full"]
    same = costs <= cap
    common = same[:, [0, 6, 7, 8, 9, 10]].all(1)
    return common[:, None] & np.column_stack((same[:, 1], same[:, 2], same[:, 3:6].all(1)))


def pre_read(route, part):
    if route["kind"] != "original":
        return np.zeros(6)
    dx, dy = abs(np.subtract(*route["xy"]))
    return np.array([1., part == "foot", part == "leg", np.log1p(dx), np.log1p(dy),
                     dx/max(dx+dy, 1e-8)])


def mirror(z, rows, y, fold):
    design = np.stack([pre_read(r, k) for r, k in zip(rows, z["part"], strict=True)])
    valid = (design[:, :1] > 0) & budget(z, "D")
    delta = (z["D"] == y[:, None]).astype(int)-(z["Full"] == y[:, None]).astype(int)
    policy = np.zeros_like(valid)
    coefficients = {}
    for f in sorted(set(fold)):
        heads = []
        for m in range(3):
            use = valid[:, m] & (fold != f) & (delta[:, m] != 0)
            train_diff = design[use]*delta[use, m, None]
            coeff = solve(train_diff, np.ones(len(train_diff)))
            heads.append(coeff)
            ix = valid[:, m] & (fold == f)
            policy[ix, m] = design[ix]@coeff > 0
        coefficients[str(f)] = heads
    return dict(always=valid, learned=policy), coefficients
