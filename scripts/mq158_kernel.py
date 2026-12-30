"""Four-view body-side readouts for MQ158. Used by mq158_fit and unit tests.

Input views are original, horizontally reflected, half-turned and vertically
reflected. All scale estimates are local to the training rows.
"""
from __future__ import annotations


def decompose(views):
    i, h, r, v = views
    return {"E": (i+h+r+v)/4, "X": (i-h-r+v)/4, "Y": (i+h-r-v)/4, "P": (i-h+r-v)/4}


def unit(kernel, train):
    scale = kernel.diagonal()[train].mean()
    if not float(scale) > 0 or float(scale) == float("inf"):
        raise ValueError("degenerate kernel")
    return kernel / scale


def build(views, train):
    """Return normalized Gram matrices. No target is consumed here."""
    def gram(x, center=False):
        if center:
            x = x - x[train].mean(0)
        return unit(x @ x.T, train)

    def expand(kernel):
        return (kernel+unit(kernel**2, train))/2

    ks = {name: gram(x, name == "E") for name, x in decompose(views).items()}
    original = [gram(x, True) for x in views]
    e, x, y, p = (ks[t] for t in "EXYP")
    ep, xy = unit(e*p, train), unit(x*y, train)
    avg, split = sum(original)/4, (e+x+y+p)/4
    # Determinant projection of (split + split**2 / s)/2, rescaled once.
    s = (split**2).diagonal()[train].mean()
    projected = unit(p/8 + (e*p+x*y)/(16*s), train)
    ks.update(native=original[0], mirror=gram(views[0]-views[1]),
              projected=projected,
              multi=avg, multi2=expand(avg), split=split, split2=expand(split),
              EP=ep, XY=xy, no_XY=(p+ep)/2, no_EP=(p+xy)/2,
              body=(2*p+ep+xy)/4,
              axis_X=(2*x+unit(e*x, train)+unit(p*y, train))/4,
              axis_Y=(2*y+unit(e*y, train)+unit(x*p, train))/4)
    return ks


# Ordinary regression heads have a free intercept. Odd representations
# cannot carry an additive constant if their reflection law is to hold.
BIAS = frozenset(("native", "E", "multi", "multi2", "split", "split2"))
ODD = ("P", "EP", "XY", "no_XY", "no_EP", "body", "projected")
SIGNS = {"body": (1, -1, 1, -1), "axis_X": (1, -1, -1, 1),
         "axis_Y": (1, 1, -1, -1)}


def fit_one(k, target, bias):
    """Regularized train block and labels only. Return dual weights and intercept."""
    import torch
    a = k + torch.eye(len(k), dtype=k.dtype, device=k.device)
    rhs = torch.stack((target, torch.ones_like(target)), 1)
    coeff = torch.cholesky_solve(rhs, torch.linalg.cholesky(a))
    b = coeff[:, 0].sum()/coeff[:, 1].sum() if bias else k.new_zeros(())
    return coeff[:, 0] - coeff[:, 1]*b, b


def fold(views, train, target):
    """Labels are ordered as the true entries of the boolean training mask."""
    import torch
    if train.dtype != torch.bool or train.ndim != 1 or not 0 < int(train.sum()) < len(train):
        raise ValueError("invalid split")
    if target.shape != (int(train.sum()),) or not (target.abs() == 1).all():
        raise ValueError("pass signed training labels only")
    weights, scores = {}, {}
    for name, k in build(views, train).items():
        a, b = fit_one(k[train][:, train], target, name in BIAS)
        pred = k[~train][:, train] @ a + b
        if not torch.isfinite(pred).all():
            raise ValueError("nonfinite score")
        scores[name] = pred
        weights[name] = torch.cat((a, b[None]))
    return weights, scores
