"""Train an MQ159 conflict gate with fold-local data only. See mq159_fit."""
import numpy as np
from mq16_fit import require
from mq159_data import HEADS

POLICIES = ("constant", "proposal", "incumbent", "pair", "confidence", "body", "magnitude",
            "native", "mirror", "split2", "axis_X", "P", "contrast")


def masks(folds, outer, inner):
    """Only train rows and the inner holdout may be materialized together."""
    require(outer in range(4) and inner in range(4) and outer != inner, "invalid fold pair")
    selected = np.flatnonzero(folds != outer)
    train = folds[selected] != inner
    require(train.any() and (~train).any(), "empty split")
    return selected, train


def features(colors, margins):
    require(colors.shape == (len(margins), 2) and margins.shape == (len(colors), len(HEADS))
            and np.isfinite(colors).all() and np.isfinite(margins).all(), "feature shape or value")
    m = dict(zip(HEADS, margins.T, strict=True))
    old = colors.mean(1)
    require(np.all(abs(old) > 1e-12), "unresolved baseline")
    offer = np.sign(m["multi2"])
    conflict = offer*old < 0
    pair = np.column_stack((abs(m["multi2"]), abs(old)))
    common = np.column_stack((pair, abs(colors[:, 0]-colors[:, 1])/2))
    columns = {k: offer*m[k] for k in HEADS[1:]}
    columns.update(magnitude=abs(m["body"]), contrast=offer*(m["body"]-m["axis_X"]))
    x = dict(constant=pair[:, :0], proposal=pair[:, :1], incumbent=pair[:, 1:], pair=pair,
             confidence=common)
    x.update({k: np.column_stack((common, v)) for k, v in columns.items()})
    require(x.keys() == set(POLICIES), "gate inventory")
    return offer, conflict, x


def ridge(x, gain):
    require(len(gain) == len(x) and len(x) > 0 and np.all(abs(gain) == 1), "conflict targets")
    mu, scale = x.mean(0), x.std(0)
    scale[scale < 1.e-12] = 1.
    z = (x-mu)/scale
    b = gain.mean()
    w = np.linalg.solve(z.T@z + np.eye(x.shape[1]), z.T@(gain-b)) if x.shape[1] else np.empty(0)
    return dict(mu=mu.tolist(), scale=scale.tolist(), weight=w.tolist(), intercept=float(b))


def predict(state, x):
    return ((x-state["mu"])/state["scale"])@np.array(state["weight"]) + state["intercept"]


def review(train_colors, train_scores, train_y, test_colors, test_scores):
    """No fold, part, id, or test target is accepted here."""
    offer, learn, design = features(train_colors, train_scores)
    _, eligible, held = features(test_colors, test_scores)
    require(train_y.shape == learn.shape and np.all(abs(train_y) == 1), "training target")
    gain = train_y[learn]*offer[learn]
    values = np.zeros((len(eligible), len(POLICIES)))
    states = {}
    if learn.any():
        for i, k in enumerate(POLICIES):
            state = ridge(design[k][learn], gain)
            states[k] = state
            values[:, i] = predict(state, held[k])
    require(np.isfinite(values).all(), "invalid gate score")
    return values, dict(n=len(gain), fixes=int((gain == 1).sum()), states=states)


def actions(eligible, values):
    require(values.ndim == 2 and len(eligible) == len(values)
            and np.isfinite(values).all(), "bad policy values")
    return eligible[:, None] & (values > 0)
