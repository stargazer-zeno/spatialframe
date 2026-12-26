"""Row-matched assignment and donor statistics for mq29_score.

The draw weights count whole prompt clusters. For donor controls both
sides of the comparison are recomputed under the same weights.
"""
import numpy as np

from mq16_fit import require
from mq29_heads import disrupt

STRATA = ("rare", "usual", "missing")


def groups(h):
    return dict(zip(STRATA, (h > 0, h < 0, h == 0)))


def interval(draws):
    valid = draws[np.isfinite(draws)]
    return dict(valid=len(valid), ci_pp=np.percentile(100*valid, [2.5, 97.5]).tolist()
                if len(valid) else None)


def summary(gain, loss, h, folds, draws):
    def part(sel):
        return dict(n=int(sel.sum()), gains=float(gain[sel].sum()), losses=float(loss[sel].sum()))
    return dict(**part(np.ones(len(h), bool)), delta_pp=100*float((gain-loss).mean()),
                **interval(draws), by_order={k: part(m) for k, m in groups(h).items()},
                by_fold=[part(folds == k) for k in range(4)])


def paired(a, b, weights, h, f):
    require(a.shape == b.shape == (len(h), 4) and a.dtype == b.dtype == bool, "assignment hits")
    gain = (a & ~b).mean(1)
    loss = (b & ~a).mean(1)
    draws = (weights @ (gain-loss))/weights.sum(1)
    cells = a.sum(0)-b.sum(0)
    return dict(**summary(gain, loss, h, f, draws), net_by_cell=cells.tolist())


def arm(v, y, h, f):
    hit = v == y[:, None]
    good = hit.mean(1)
    return dict(correct=float(good.sum()), accuracy=float(good.mean()), all=int(hit.all(1).sum()),
                fail_any=int((~hit.all(1)).sum()), none=int((~hit.any(1)).sum()),
                correct_by_cell=hit.sum(0).tolist(), ties=(v == 0).sum(0).tolist(),
                by_order={k: float(good[m].sum()) for k, m in groups(h).items()},
                by_fold=[float(good[f == k].sum()) for k in range(4)])


def block(own, alt, weights):
    """Within a unique-source group use every other row exactly once as donor.

    An absent recipient contributes zero, even if no donor was sampled.
    Any active row with zero weighted donors invalidates the entire draw.
    """
    n = len(own)
    require(n > 1 and weights.shape[1] == n and own.shape == (n, 4)
            and alt.shape == (n, n, 4) and own.dtype == alt.dtype == bool, "donor group")
    idx = np.arange(n)
    require(np.array_equal(alt[idx, idx], own), "self control")
    gain = (own[:, None, :] & ~alt).mean(2)
    loss = (~own[:, None, :] & alt).mean(2)
    den = weights.sum(1, keepdims=True)-weights
    require((den >= 0).all() and (weights >= 0).all(), "bad weights")
    numerator = weights @ (gain-loss).T
    per_row = np.divide(numerator, den, out=np.zeros_like(numerator), where=den > 0)
    counts = (per_row*weights).sum(1)
    counts[((den == 0) & (weights > 0)).any(1)] = np.nan
    delta = (own[:, None, :].astype(float)-alt).sum(1)/(n-1)
    return gain.sum(1)/(n-1), loss.sum(1)/(n-1), counts, delta


def donor(d, y, weights, params, kind):
    h, f, s, u = (d[k] for k in ("order", "fold", "S_raw", "U"))
    key = "B" if kind == "B_identity" else "M"
    active = h != 0
    own = d[key] == y[:, None]
    gain, loss = np.zeros((2, len(h)))
    effect = np.zeros(len(weights))
    by_cell = np.zeros(4)
    pairs = 0
    for k in range(4):
        pool = active & (f == k)
        parts = [pool & (h == sign) for sign in (-1, 1)] if kind == "action" else [pool]
        for mask in parts:
            n = int(mask.sum())
            pairs += n*(n-1)
            pred = disrupt(s[mask], u[mask], h[mask], params[f"fold{k}_M"], kind)
            require(np.array_equal(pred[np.arange(n), np.arange(n)], d[key][mask]), "self mismatch")
            alt = pred == y[mask, None, None]
            gain[mask], loss[mask], net, cells = block(own[mask], alt, weights[:, mask])
            effect += net
            by_cell += cells.sum(0)
    require(np.isclose(by_cell.mean(), (gain-loss).sum()), "assignment accounting")
    return dict(**summary(gain, loss, h, f, effect/weights.sum(1)), pairs=pairs, reference=key,
                expected_correct=float(own.mean(1).sum()-gain.sum()+loss.sum()),
                net_by_cell=by_cell.tolist())
