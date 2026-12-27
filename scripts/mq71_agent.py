"""MQ71 counterfactual two-action training and metered deployment.

Called by mq71_predict.py. Inputs are anonymous screen margins, signed geometry
and a small labeled source block. Returns frozen weights, choices and traces.
"""
import numpy as np

from mq16_fit import require
from mq25_score import sign
from mq69_agent import Environment, rank, budgets
from mq69_replay import palette
from mq71_data import SEED

TEMP = .35
DECAY = .05
LEARN = ("J", "B", "V", "E")
TOOLS = ("fold", "confidence", "height", "shuffle")
ARMS = LEARN+("P", "L", "Q", "R", "F")+TOOLS


def sigmoid(x):
    return np.exp(-np.logaddexp(0., -x))


def soft_quota(priority, count):
    require(0 < count < len(priority) and np.isfinite(priority).all(), "soft quota")
    low, high = priority.min()-40*TEMP, priority.max()+40*TEMP
    for _ in range(52):
        center = (low+high)/2
        if sigmoid((priority-center)/TEMP).sum() > count:
            low = center
        else:
            high = center
    p = sigmoid((priority-center)/TEMP)
    require(abs(p.sum()-count) < 1e-8, "expected cost")
    return p


def pose(x, arm):
    z = np.tanh(x/[.1, .1, .2])
    if arm == "B":
        z[:, 0] = 0
    if arm == "V":
        z[:] = 0
    return z


def readout(x, g):
    return np.column_stack((x, g))


def routing(u, g):
    a = np.tanh(u/3.)
    return np.column_stack((abs(a), abs(g), g*a[:, None]))


def rule(u, tie):
    a, b = budgets(len(u))
    rows = rank(-abs(u), a+2*b, tie)
    return np.isin(np.arange(len(u)), rows)


def objective(w, data, ordinary):
    """Expected action loss under an entropy-regularized fixed-mass gate."""
    u, m, g, y, count = data
    a = readout(u, g)
    b = readout(m, g)
    z = routing(u, g)
    no, yes = u+a @ w[:4], m+b @ w[4:8]
    s = -abs(u)/3+z @ w[8:]
    l0, l1 = np.logaddexp(0., -y*no), np.logaddexp(0., -y*yes)
    n = len(y)
    p = np.full(n, .5) if ordinary else soft_quota(s, count)
    val = ((1-p)*l0+p*l1).mean()
    grad = np.zeros_like(w)
    grad[:4] = a.T @ (-(1-p)*y*sigmoid(-y*no))/n
    grad[4:8] = b.T @ (-p*y*sigmoid(-y*yes))/n
    if not ordinary:
        q = p.clip(1e-15, 1-1e-15)
        val += TEMP*(p*np.log(q)+(1-p)*np.log1p(-q)).mean()
        slope = p*(1-p)/TEMP
        # d threshold / d score is the normalized slope. Constant offsets cancel.
        diff = l1-l0+s
        centered = diff-np.average(diff, weights=slope)
        grad[8:] = z.T @ (slope*centered)/n
    return val+DECAY*(w @ w)/2, grad+DECAY*w


def fit(bank, geometry, arm):
    v = geometry["valid"]
    g = pose(geometry["features"][v], arm)
    u = bank["screen"]
    y = (bank["y"]*bank["ref"])[v]
    require(len(u) == 84 and len(y) == 69 and np.isin(y, [-1, 1]).all()
            and np.isfinite(u).all() and arm in LEARN, "source only")
    tie = np.random.default_rng(SEED).random(len(u))
    batches = [(u[v, j], u[v].mean(1), g, y, int(rule(u[:, j], tie)[v].sum())) for j in (0, 1)]
    w = np.zeros(15)
    trace = []
    for i in range(161):
        loss, grad = zip(*(objective(w, b, arm == "E") for b in batches))
        trace.append(np.mean(loss))
        if i < 160:
            w -= .3*np.mean(grad, axis=0)
    require(np.isfinite(w).all(), "finite parameters")
    return w, np.array(trace)


def deploy(bank, geometry, mode, arm, params):
    require(arm in ARMS and set(bank) == {"h", "single", "screen", "direct", "j"}, "schema")
    h = bank["h"]
    pair = np.flatnonzero(h)
    require(not geometry["valid"][h == 0].any(), "missing pair")
    use = geometry["valid"][pair]
    x = geometry["features"].copy()
    if arm in ("shuffle", "P"):
        x[:, 0] = x[geometry["perm"], 0]
    x = x[pair]
    g = pose(x, arm)
    w = params[arm if arm in LEARN else "J"]
    single = bank["single"]
    pred = single.copy()
    fallback = (h == 0) & (single == 0)
    pred[fallback] = sign(bank["direct"][fallback].mean(1))
    calls = np.zeros((len(h), 3), bool)
    calls[fallback, 2] = True
    j = palette(bank, mode)[pair]
    env = Environment(bank["screen"][pair], bank["direct"][pair], h[pair], j)
    u = env.call(0, np.arange(len(pair)))
    tie = np.random.default_rng(SEED).random(len(pair))
    swap = rule(u, tie)
    if arm == "F":
        swap[:] = True
    if arm in ("J", "B", "V", "P", "Q"):
        score = -abs(u)/3+routing(u, g) @ w[8:]
        hit = rank(score[use], int(swap[use].sum()), tie[use])
        swap[use] = False
        swap[np.flatnonzero(use)[hit]] = True
    chosen = np.flatnonzero(swap)
    m = u.copy()
    m[chosen] = (u[chosen]+env.call(1, chosen))/2
    val = m.copy()
    if arm in LEARN+("L", "P"):
        for mask, coef in ((use & ~swap, w[:4]), (use & swap, w[4:8])):
            val[mask] += readout(m[mask], g[mask]) @ coef
    if arm in TOOLS:
        val[use] = x[use, TOOLS.index(arm) % 3]
    pred[pair] = sign(val)*h[pair]
    calls[pair] = env.paid
    return pred, calls
