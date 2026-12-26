"""MQ35 frozen linear interventions, called by mq35_run.

Columns index observed input, rows index coefficients. Values are scores
before sign. Unmarked questions always receive the original H fallback.
"""
import numpy as np

from mq16_fit import require
from mq25_score import sign
from mq29_heads import CELLS

AXES = {"color": 1, "option": 2}
CONDITIONS = ("M", "shared_color", "shared_all", "color", "option", "both",
              "SA", "SA_high", "SA_low", "SA_both", "BBh", "H")


def grid(s, t, h, weights):
    """Cross high/low input pairs with all heads within the same outer fold."""
    n = len(h)
    require(h.shape == (n,) and np.isin(h, [-1, 0, 1]).all() and
            s.shape == t.shape == (n, 2) and weights.shape == (n, 4, 3) and
            all(np.isfinite(v).all() for v in (s, t, weights)), "bad input")
    x = np.stack([np.column_stack((s[:, i], t[:, j], np.ones(n))) for i, j in CELLS], axis=1)
    values = weights @ x.transpose(0, 2, 1)
    values[h == 0] = s[h == 0].mean(1)[:, None, None]
    require(np.isfinite(values).all(), "invalid grid")
    return values


def heads(params, name, folds):
    require(folds.ndim == 1 and np.issubdtype(folds.dtype, np.integer)
            and np.isin(folds, range(4)).all(), "unknown fold")
    table = np.stack([params[f"fold{k}_{name}"] for k in range(4)])
    return table[folds]


def pool(v, step):
    require(v.ndim == 2 and v.shape[1] == 4 and step in (1, 2), "axis")
    return (v + v[:, np.arange(4) ^ step]) / 2


def policies(m, sa, baseline):
    """Pool coefficients at fixed input, or matched scores over extra views."""
    n = len(m)
    require(m.shape == sa.shape == (n, 4, 4) and np.isfinite(m).all() and
            np.isfinite(sa).all(), "grids")
    ids = np.arange(4)
    d, a = m[:, ids, ids], sa[:, ids, ids]
    same = (d + m[:, ids ^ 1, ids])/2
    def complete(v):
        return np.repeat(v.mean(1, keepdims=True), 4, axis=1)
    values = dict(M=d, shared_color=same, shared_all=m.mean(1),
                  color=pool(d, 1), option=pool(d, 2), both=complete(d),
                  SA=a, SA_high=pool(a, 1), SA_low=pool(a, 2), SA_both=complete(a))
    pred = {k: sign(v).astype(np.int8) for k, v in values.items()}
    pred.update(BBh=baseline["BBh"], H=baseline["H"])
    require(all(np.array_equal(pred[k], baseline[k]) for k in ("M", "SA")), "diagonal drift")
    return pred


def edges(m, h, axis):
    """For each edge cross its two inputs and heads in both directions."""
    step = AXES[axis]
    first = np.array([0, 3 ^ step])
    last = first ^ step
    x = m[h != 0]
    a, b, c, d = (x[:, j, k] for j, k in ((first, first), (first, last),
                                           (last, first), (last, last)))
    obs = ((b-a)+(d-c))/2
    coef = ((c-a)+(d-b))/2
    np.testing.assert_allclose(obs+coef, d-a, rtol=0, atol=1e-12)
    p, q, r, s = map(sign, (a, b, c, d))
    changed = p != s
    image = (p != q) | (r != s)
    head = (p != r) | (q != s)
    def categorize(left, right):
        return dict(input_only=int((left & ~right).sum()), head_only=int((right & ~left).sum()),
                    mixed=int((left & right).sum()), neither=int((~left & ~right).sum()))
    def counts(mask):
        return categorize(image[mask], head[mask])
    altered = changed.any(1)
    joint = categorize((image & changed).any(1)[altered], (head & changed).any(1)[altered])
    require(not joint["neither"], "changed without path")
    return dict(edges=int(changed.size), changed=int(changed.sum()), changed_edges=counts(changed),
                unchanged_edges=counts(~changed), changed_questions=int(altered.sum()),
                questions_on_changed_edges=joint, input_at_original=int((p != q).sum()),
                input_at_swapped=int((r != s).sum()), head_at_original=int((p != r).sum()),
                head_at_swapped=int((q != s).sum()),
                abs_input=float(abs(obs).mean()), abs_head=float(abs(coef).mean()),
                abs_total=float(abs(d-a).mean()))
