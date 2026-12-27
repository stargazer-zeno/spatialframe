"""Paired counts and equal-budget review for mq76_score using fixed decisions.

All vectors below are per query. Keyed frames are used only for paired diagnostics.
"""
import numpy as np

from mq75_data import require


def aggregate(chosen, passed, truth, frame):
    require(np.all((passed == 0) | (chosen == passed)), "acceptance changed answer")
    hit, yes = chosen == truth, passed != 0
    _, groups, sizes = np.unique(frame, return_inverse=True, return_counts=True)
    require(np.isin(sizes, [1, 2]).all(), "frame multiplicity")
    counts = np.bincount(groups, weights=hit.astype(int))
    return dict(correct=int(hit.sum()), both=int((counts == 2).sum()),
                single=int(((sizes == 1) & (counts == 1)).sum()),
                accepted=int(yes.sum()), false_accept=int((yes & ~hit).sum()),
                deferred=int((~yes).sum()), errors_referred=int((~yes & ~hit).sum()),
                ties=int((chosen == 0).sum()))


def paired(a, b, truth, frame):
    """a versus b. Drop one complete frame at a time."""
    delta = (a == truth).astype(int) - (b == truth).astype(int)
    _, group = np.unique(frame, return_inverse=True)
    omitted = delta.sum() - np.bincount(group, weights=delta)
    return dict(gain=int((delta > 0).sum()), harm=int((delta < 0).sum()),
                net=int(delta.sum()), leave_one_frame_out=[int(omitted.min()), int(omitted.max())])


def lowest(scores, errors, k, missing):
    """Expected errors found at cutoff k. Share capacity uniformly across tied scores."""
    s = np.asarray(scores, float)
    require(len(errors) == len(s) and int(missing.sum()) <= k <= len(s)
            and np.isfinite(s[~missing]).all(), "review budget or ranking")
    total = float(errors[missing].sum())
    remaining = k - int(missing.sum())
    if not remaining:
        return total
    scores, errors = s[~missing], errors[~missing]
    boundary = np.sort(scores)[remaining-1]
    lower, tied = scores < boundary, scores == boundary
    return float(total + errors[lower].sum() + errors[tied].mean() * (remaining - lower.sum()))


def stable(chosen, alternates):
    """Only retain answers accepted consistently under all supplied variants."""
    return np.where(np.all(np.stack(alternates) == chosen, axis=0), chosen, 0)


def review(passed, chosen, truth, missing, quality, gap):
    errors = chosen != truth
    k = int((passed == 0).sum())
    require((passed[missing] == 0).all(), "missing evidence accepted")
    found = int(errors[passed == 0].sum())
    controls = {name: lowest(score, errors, k, missing)
                for name, score in (("random", np.zeros(len(errors))), ("confidence", quality),
                                    ("gap", abs(gap)))}
    return dict(k=k, found=found, missed=int(errors.sum()) - found, controls=controls,
                advance=bool(0 < k < len(errors) and found > max(controls.values()) + 1e-10))


def crossed(errors):
    h, hand, obj, both = (errors[k].astype(int) for k in ("HH", "SH", "HS", "SS"))
    cells = {}
    for row in zip(h, hand, obj, both):
        key = "".join(map(str, row))
        cells[key] = cells.get(key, 0) + 1
    return dict(order=["HH", "SH", "HS", "SS"], patterns=cells,
                interaction=int((both - hand - obj + h).sum()),
                joint_only=cells.get("0001", 0),
                hand_only_persists=cells.get("0101", 0),
                object_only_persists=cells.get("0011", 0),
                corrected_by_S=int(((both == 0) & (h == 1)).sum()))
