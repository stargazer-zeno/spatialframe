"""Unseen-turn support and frozen decisions. No labels or parameter updates."""
import numpy as np
from mq16_fit import require
from mq158_score import SEED
from mq159_gate import predict

TOL = 1e-12
MAIN = ("body", "P")
CONTROLS = ("axis_X", "native", "split2")


def sign(x):
    require(np.isfinite(x).all(), "invalid score")
    return np.where(abs(x) <= TOL, 0, np.sign(x))


def variants(s, r):
    u, v = (s+r)/2, (s-r)/2
    np.testing.assert_allclose(u+v, s, atol=TOL)
    np.testing.assert_allclose(u-v, r, atol=TOL)
    np.testing.assert_allclose(u*u+v*v, (s*s+r*r)/2, atol=TOL)
    return dict(raw=s, half=s/2, plus=u, minus=v, turn=r,
                plus_sign=abs(s)*sign(u), minus_sign=abs(s)*sign(v))


def summary(s, r):
    require(len(s) == len(r) and len(s) > 0, "empty responses")
    x = variants(s, r)
    u, v = x["plus"], x["minus"]
    denom = np.sum(u*u + v*v)
    good = (sign(s) != 0) & (sign(r) != 0)
    def stats(t):
        return dict(zero=int((sign(t) == 0).sum()), mean_abs=float(np.mean(abs(t))),
                    energy=float(np.mean(t*t)))
    return dict(n=len(s), nonzero=int(good.sum()), same=int(((sign(s) == sign(r)) & good).sum()),
                corr=float(np.corrcoef(s, r)[0, 1]) if s.std() > 0 and r.std() > 0 else None,
                plus_share=float(u@u/denom) if denom > 0 else None,
                raw_larger=int((abs(s)-abs(r) > TOL).sum()),
                turn_larger=int((abs(r)-abs(s) > TOL).sum()),
                equal=int((abs(abs(s)-abs(r)) <= TOL).sum()),
                raw=stats(s), turn=stats(r), plus=stats(u), minus=stats(v))


def frozen(states, fold, common, offer, head, value):
    design = common if value is None else np.column_stack((common, offer*value))
    est = np.full(len(offer), np.nan)
    for f, bank in enumerate(states):
        sel = fold == f
        est[sel] = predict(bank[head], design[sel])
    require(np.isfinite(est).all(), "invalid gate")
    return est


def assign(scores, known, pool, folds, ties, reference):
    """Fixed policies and a common resolvable pool with per-fold quotas."""
    require(scores.keys() == known.keys() and len(set(ties)) == len(ties), "policy inventory")
    natural = {k: pool & known[k] & (x > 0) for k, x in scores.items()}
    common = pool & np.logical_and.reduce(list(known.values()))
    forced = {k: np.zeros_like(pool) for k in scores}
    prob = np.zeros(len(pool))
    quotas = []
    for f in range(4):
        ids = np.flatnonzero(common & (folds == f))
        target = int((reference & (folds == f)).sum())
        k = min(len(ids), target)
        quotas.append([target, k, len(ids)])
        if not len(ids):
            continue
        prob[ids] = k/len(ids)
        for name, value in scores.items():
            require(np.isfinite(value).all(), "invalid ranking")
            selected = ids[np.lexsort((ties[ids], -value[ids]))[:k]]
            forced[name][selected] = True
    require(len(set(int(v.sum()) for v in forced.values())) == 1, "unequal decisions")
    return natural, forced, prob, quotas


def policies(original, turned, states, folds, common, offer, pool, active, reference):
    values, defined = {}, {}
    ties = np.random.default_rng(SEED).permutation(len(active))[active]
    def add(key, head, raw):
        defined[key] = np.ones_like(pool) if raw is None else sign(raw) != 0
        values[key] = frozen(states, folds, common, offer, head, raw)

    add("confidence", "confidence", None)
    for k in MAIN:
        v = variants(original[k], turned[k])
        for tag, s in v.items():
            add(k+"_"+tag, k, s)
        # An affine gate turns the average of the two interventions into pure attenuation.
        np.testing.assert_allclose((values[k+"_plus"]+values[k+"_minus"])/2, values[k+"_half"],
                                   rtol=0, atol=TOL)
    for k in CONTROLS:
        add(k+"_raw", k, original[k])
        add(k+"_mean", k, (original[k]+turned[k])/2)
    natural, forced, prob, quota = assign(values, defined, pool, folds, ties, reference)
    np.testing.assert_array_equal(natural["body_raw"], reference)
    return values, defined, natural, forced, prob, quota


def permuted(s, donor):
    ok = donor >= 0
    require(np.all(donor[ok] != np.flatnonzero(ok))
            and set(donor[ok]) == set(np.flatnonzero(ok)), "donors must be a derangement")
    x = s.copy()
    x[ok] = s[donor[ok]]
    return x
