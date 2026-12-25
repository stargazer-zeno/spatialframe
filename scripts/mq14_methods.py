"""Label-free MindCube Among routing and controls for the MQ14 scorer.

Call methods(scores, single, variant) with raw logits in semantic object order.
Each result is [group, 8 questions, 4 objects]. The eight questions alternate
left, right for each displayed slot. Only *_joint assumes a bijection.
"""
from itertools import permutations

import numpy as np


_MASK_PREFIX = {"full": "gray", "roll": "roll", "swap": "swap"}
_ASSIGNMENTS = np.array(list(permutations(range(4))))


def _physical(n, variant):
    """Map each displayed slot to the original physical camera index."""
    if variant not in _MASK_PREFIX:
        raise ValueError(f"Unknown MQ14 variant: {variant}")
    cameras = np.tile(np.arange(4), (n, 1))
    if variant == "swap":
        cameras[::2] = (0, 3, 2, 1)
        cameras[1::2] = (2, 1, 0, 3)
    return cameras


def slots(n, variant):
    """Return [n, 8] slot indices for query, evidence, other neighbor, opposite."""
    physical = _physical(n, variant)
    inverse = physical.argsort(axis=1)
    at = physical.repeat(2, axis=1)
    step = np.tile([-1, 1], 4)

    def lookup(delta):
        return np.take_along_axis(inverse, (at + delta) % 4, axis=1)

    return lookup(0), lookup(step), lookup(-step), lookup(2)


def _joint(values):
    """One object per view, maximizing summed logits. A tied group abstains."""
    totals = values[:, np.arange(4), _ASSIGNMENTS].sum(axis=-1)
    winners = totals == totals.max(axis=1, keepdims=True)
    assigned = np.eye(4)[_ASSIGNMENTS[totals.argmax(axis=1)]]
    assigned[winners.sum(axis=1) != 1] = 0
    return assigned


def _checked(values, shape, name):
    arr = np.asarray(values, dtype=np.float64)
    if arr.shape != shape or not np.isfinite(arr).all():
        raise ValueError(f"{name} requires finite logits of shape {shape}")
    return arr


def methods(scores, single, variant):
    """Compute predictions without reading target labels or fitting parameters.

    scores maps variant and masked-slot names to [G, 8, 4] semantic logits.
    single uses [G, physical camera, option rotation, semantic object]. Keep
    groups in original order to preserve the parity of the MQ13 swap schedule.
    """
    n = len(single)
    q, e, d, _ = slots(n, variant)
    shape = (n, 8, 4)
    direct = _checked(scores[variant], shape, variant)
    prefix = _MASK_PREFIX[variant]
    keys = [f"{prefix}{i}" for i in range(4)]
    masked = np.stack([_checked(scores[k], shape, k) for k in keys], axis=2)
    groups = np.arange(n)[:, None]
    questions = np.arange(8)
    without_q = masked[groups, questions, q]
    without_e = masked[groups, questions, e]
    without_d = masked[groups, questions, d]
    out = {
        "direct": direct,
        "route": without_q + without_d - without_e,
        "mask_query": without_q,
        "reverse": without_q + without_e - without_d,
        "mean_masks": masked.mean(axis=2),
    }
    if variant == "full":
        out["clear"] = _checked(scores["clear"], shape, "clear")

    # Direct scores are already in display order. Single-view scores need the
    # same permutation before gathering the evidence slot of each question.
    neighbor = direct.reshape(n, 4, 2, 4).mean(axis=2)
    original = _checked(single, (n, 4, 4, 4), "single").mean(axis=2)
    for name, table in (("neighbor", neighbor), ("single", original[groups, _physical(n, variant)])):
        out[name] = table[groups, e]
        out[name + "_joint"] = _joint(table)[groups, e]
    return out
