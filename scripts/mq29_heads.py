"""Fit and apply the fixed two-input policies used by mq29_fit and mq29_score.

The four assignments are separate randomized outcomes, not an ensemble.
Only calibration rows can estimate a marker or option preference.
"""
from itertools import product
import numpy as np

from mq16_fit import require
from mq25_score import sign
from mq28_heads import ridge, infer

CELLS = tuple(product(range(2), repeat=2))
DUAL = ("S", "B", "SS", "BB", "BBh", "anchor")
SINGLE = ("M", "SA", "s", "b", "sh", "fixed", "add", "interaction")
SHARED = ("pooled", "centered")
ARMS = DUAL + SINGLE + SHARED


def validate(s, a, u, h):
    n = len(h)
    require(h.shape == (n,) and np.isin(h, [-1, 1]).all(), "bad hand sign")
    require(all(x.shape == (n, 2) and np.isfinite(x).all() for x in (s, a, u)), "bad margins")


def design(s, a, u, h):
    """One version at a time. Columns contain no unseen option or color scores."""
    return dict(M=np.column_stack((s, h*u)), SA=np.column_stack((s, a)),
                s=s[:, None], b=(h*u)[:, None], sh=np.column_stack((s, h)),
                fixed=np.column_stack((s, -u)), add=np.column_stack((s, u, h)),
                interaction=np.column_stack((s, u, h, h*u)))


def doubles(s, b, h):
    return dict(SS=s, BB=b, BBh=np.column_stack((b, h)),
                anchor=np.column_stack((s.mean(1), b.mean(1))))


def correct(s, u, h, i, j, shift):
    return np.column_stack((s-(1-2*i)*shift[0], h*(u-(1-2*j)*shift[1])))


def train(s, a, u, h, y):
    validate(s, a, u, h)
    require(y.shape == h.shape and np.isin(y, [-1, 1]).all(), "nonbinary answers")
    pars = {k: ridge(x, y) for k, x in doubles(s, h[:, None]*u, h).items()}
    pars["shift"] = np.array([.5*(x[:, 0]-x[:, 1]).mean() for x in (s, u)])
    rows = [design(s[:, i], a[:, j], u[:, j], h) for i, j in CELLS]
    for k in SINGLE:
        pars[k] = np.stack([ridge(r[k], y) for r in rows])
    pars["pooled"] = ridge(np.vstack([r["M"] for r in rows]), np.tile(y, 4))
    x = np.vstack([correct(s[:, i], u[:, j], h, i, j, pars["shift"]) for i, j in CELLS])
    pars["centered"] = ridge(x, np.tile(y, 4))
    return pars


def serve(s, a, u, h, cell, pars):
    """For one assignment no score from the alternative assignment is passed."""
    i, j = CELLS[cell]
    x = design(s, a, u, h)
    result = {k: infer(x[k], pars[k][cell]) for k in SINGLE}
    result["pooled"] = infer(x["M"], pars["pooled"])
    result["centered"] = infer(correct(s, u, h, i, j, pars["shift"]), pars["centered"])
    return result


def evaluate(s, a, u, h, pars):
    validate(s, a, u, h)
    b = h[:, None]*u
    base = dict(S=s.mean(1), B=b.mean(1))
    base.update({k: infer(x, pars[k]) for k, x in doubles(s, b, h).items()})
    result = {k: np.repeat(sign(v)[:, None], 4, axis=1) for k, v in base.items()}
    rows = [serve(s[:, i], a[:, j], u[:, j], h, cell, pars)
            for cell, (i, j) in enumerate(CELLS)]
    for k in SINGLE+SHARED:
        result[k] = sign(np.column_stack([row[k] for row in rows]))
    return result


def disrupt(s, u, h, slopes, kind):
    """All recipient × donor × assignment outcomes in one compatible group."""
    require(kind in ("identity", "action", "B_identity"), "bad intervention")
    require(kind != "action" or len(set(h)) == 1, "mixed signs")
    require(slopes.shape == (4, 3), "wrong fit")
    if kind == "B_identity":
        v = u.mean(1)[:, None]*h[None, :]
        return np.repeat(sign(v)[:, :, None], 4, axis=2)
    out = []
    for (i, j), (p, q, bias) in zip(CELLS, slopes):
        alt = h[:, None]*u[None, :, j] if kind == "action" else u[:, j, None]*h[None, :]
        out.append(sign(p*s[:, i, None]+q*alt+bias))
    return np.stack(out, axis=2)
