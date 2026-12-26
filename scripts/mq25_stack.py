"""Nested MQ25 calibration and held-out readout. Called by mq25_fit.

The full model differs from its additive control only by one residualized
interaction, constrained to a nonnegative slope.
"""
import numpy as np

from mq16_fit import require


def basis(shared, parts):
    """s, hand, same use gold train labels. q,d+,d- use only combined teacher labels."""
    s, g, c, q, p, m = shared.T
    u, v = parts.T
    y_only = np.stack([np.ones(len(s)), s, g, c], axis=1)
    teacher = np.column_stack([y_only, q])
    rich = np.column_stack([teacher, q*q, p, m])
    full = np.column_stack([rich, u, v])
    return dict(y_only=y_only, teacher=teacher, combined=rich, base=full,
                compact=np.column_stack([teacher, u, v]),
                y_curve=np.column_stack([y_only, s*s, g*g, c*c, s*g, s*c, g*c]),
                calibrated=y_only[:, :2])


def columns(shared, parts):
    s, q = shared[:, 0], shared[:, 3]
    u, v = parts.T
    return dict(product=u*v, rotated=(u*u-v*v)/2, square=s*s, cross=s*q)


def solve(train, y):
    return np.linalg.lstsq(train, y, rcond=1e-12)[0]


def extend(x, target, column, linear):
    """Frisch-Waugh-Lovell projection. Return constrained and free heads."""
    projection = solve(x, column)
    residual = column-x @ projection
    power = float(residual @ residual)
    gamma = float(residual @ (target-x @ linear)/power) if power >= 1e-12 else 0.

    def head(v):
        return np.r_[linear-v*projection, v]

    return head(max(gamma, 0.)), head(gamma), power


def calibrate(shared, parts, target, reduced=False):
    b = basis(shared, parts)
    a = columns(shared, parts)
    result = {k: solve(v, target) for k, v in b.items() if not reduced or k == "base"}
    main, free, power = extend(b["base"], target, a["product"], result["base"])
    result["product"] = main
    if not reduced:
        result["free"] = free
        for key in ("rotated", "square", "cross"):
            _, result[key], _ = extend(b["base"], target, a[key], result["base"])
        result["small"], _, _ = extend(b["compact"], target, a["product"], result["compact"])
    return result, power


def infer(shared, parts, weights):
    base = basis(shared, parts)
    col = columns(shared, parts)
    out = {}
    for name, b in weights.items():
        if name in base:
            x = base[name]
        else:
            matrix = base["compact" if name == "small" else "base"]
            term = "product" if name in ("free", "small") else name
            x = np.column_stack([matrix, col[term]])
        out[name] = x @ b
    return out


def stack(inner, outer, y):
    """Every training pair is one question in each order with the same sign."""
    s, a = inner
    t, b = outer
    target = np.repeat(y, 2)
    require(len(s) == len(target) == len(a) and len(t) == len(b), "stack alignment")
    require(a.shape[1:] == b.shape[1:], "randomization axis")
    result, powers = [], []
    params = {}
    for j in range(a.shape[1]):
        coefs, power = calibrate(s, a[:, j], target, j > 0)
        if j == 0:
            params = coefs
        result.append(infer(t, b[:, j], coefs))
        powers.append(power)
    scores = result[0]
    scores.update({k: t[:, j] for j, k in enumerate(("direct", "hand", "same", "q"))})
    u, v = b[:, 0].T
    scores.update(raw=u*v, reverse=-u)
    random = np.stack([[z["base"], z["product"]] for z in result[1:]], axis=-1)
    return scores, random, params, powers
