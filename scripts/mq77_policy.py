"""Pure decision functions for MQ77. Used by preparation, selection and scoring.

Margins have a common positive-right orientation. No policy receives a row key.
"""
import numpy as np


def require(ok, why):
    if not ok:
        raise ValueError(why)


def sign(x):
    require(np.isfinite(x).all(), "nonfinite margin")
    return np.where(np.abs(x) <= 1e-12, 0, np.sign(x)).astype(int)


def order(raw, choice=False):
    """Align two mirrored prompts to the second candidate or the right body side."""
    z = np.asarray(raw, dtype=float)
    require(z.ndim == 3 and z.shape[1:] == (2, 10) and np.isfinite(z).all(), "logits")
    m = (z[:, :, 1] - z[:, :, 0] if choice else
         np.logaddexp(z[:, :, 8], z[:, :, 9]) - np.logaddexp(z[:, :, 6], z[:, :, 7]))
    return m * [1, -1]


def first(values, starts):
    require(values.shape == (len(starts), 2) and np.isin(starts, [0, 1]).all(), "schedule")
    return values[np.arange(len(values)), starts]


def schedules(sha):
    code = np.array([int(s[-1], 16) for s in sha])
    return {"hash": (code % 2, code // 2 % 2),
            **{str(j) + str(k): (np.full(len(code), j), np.full(len(code), k))
               for j in (0, 1) for k in (0, 1)}}


def state(visible):
    require(visible.ndim == 2 and visible.shape[1] == 2, "two first margins")
    a, d = visible.T
    conflict = sign(d) != sign(a)
    stronger = abs(d) > abs(a)
    return 2 * conflict.astype(int) + stronger.astype(int)


def controls(visible):
    cells = state(visible)
    return dict(A=np.zeros(len(cells), bool), D=np.ones(len(cells), bool),
                margin=(cells % 2 == 1), conflict=(cells >= 2))


def delta(outcomes, y):
    require(outcomes.shape == (len(y), 2) and np.isin(y, [-1, 1]).all()
            and np.isin(outcomes, [-1, 0, 1]).all(), "paired candidates")
    return (outcomes[:, 1] == y).astype(int) - (outcomes[:, 0] == y).astype(int)


def table(visible, outcomes, y):
    c = state(visible)
    require(len(c) == len(y), "unpaired inputs")
    net = np.bincount(c, weights=delta(outcomes, y), minlength=4)
    n = np.bincount(c, minlength=4)
    return net.astype(int), n


def bound(visible, outcomes, y, nouns):
    change = delta(outcomes, y)
    net, counts = table(visible, outcomes, y)
    fixed = int((outcomes == y[:, None]).sum(axis=0).max())
    row_extra = int(min((change == 1).sum(), (change == -1).sum()))
    cell_extra = int(np.maximum(net, 0).sum() - max(0, net.sum()))
    directions = {key: dict(count=int(mask.sum()), nouns=len(np.unique(nouns[mask])))
                  for key, mask in (("only_A", change < 0), ("only_D", change > 0))}
    require(0 <= cell_extra <= row_extra and
            fixed + row_extra == int((outcomes == y[:, None]).any(axis=1).sum()), "ceilings")
    return dict(n=len(y), fixed=fixed, extra_photo=row_extra, extra_cell=cell_extra,
                **directions, net=net.tolist(), cells=counts.tolist(),
                neither=int((outcomes != y[:, None]).all(axis=1).sum()),
                both=int((outcomes == y[:, None]).all(axis=1).sum()))


def sufficient(record):
    return (record["extra_photo"] >= 3 and record["only_A"]["nouns"] >= 3
            and record["only_D"]["nouns"] >= 3)


def transfer(source, outcomes, y, noun, new):
    net, counts = table(source, outcomes, y)
    loo = np.zeros(len(y), bool)
    for name in np.unique(noun):
        test = noun == name
        train = ~test
        other = table(source[train], outcomes[train], y[train])[0]
        loo[test] = other[state(source[test])] > 0
    return loo, net[state(new)] > 0, dict(net=net.tolist(), counts=counts.tolist(),
                                         mean=np.divide(net, np.maximum(1, counts)).tolist())
