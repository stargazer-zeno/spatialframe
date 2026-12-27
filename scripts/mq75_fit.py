"""Fit the frozen MQ75 feature controls with participant-disjoint prediction.

python -B scripts/mq75_fit.py FEATURES NEW_DIR
Consumes sealed training geometry and writes private fold coefficients and logits.
"""
import argparse
from pathlib import Path
import sys

import numpy as np

from mq8_data import digest, dump
from mq75_data import SEED, read, require

ARMS = ("B", "P", "I", "S", "X")


def cycle(n, fold):
    require(n > 1, "cannot derange")
    order = np.random.default_rng(SEED + fold).permutation(n)
    perm = np.empty(n, dtype=int)
    perm[order] = np.roll(order, 1)
    return perm


def design(x, y, fold):
    signed = y[..., None] * (x[:, :, 1] - x[:, :, 0])
    dual = y[:, 1] != 0
    d = x[dual].copy()
    d[..., :2] = 0
    # Removing the linked hand decreases its signed margin by that hand's
    # local score. On the other query only the magnitude is used.
    owner = y[dual, :, None] == [-1, 1]
    require(np.all(owner.sum(axis=1) == 1), "one target per hand")
    u = (d * owner[..., None]).sum(axis=1).reshape(-1, x.shape[-1])
    z = (d * ~owner[..., None]).sum(axis=1)
    shuffled = z[cycle(len(z), fold)].reshape(u.shape)
    return signed[y != 0], signed[dual].sum(axis=1), u, z.reshape(u.shape), shuffled


def softplus(values, jac):
    loss = np.logaddexp(0, values)
    return loss.mean(), np.exp(values - loss) @ jac / len(values)


def objective(w, data, arm):
    require(arm in ARMS, "unknown loss")
    single, pair, u, z, shuffled = data
    value, grad = softplus(-single @ w, -single)
    value += .0005 * (w @ w)
    grad += .001 * w
    if arm == "B":
        return value, grad
    if arm == "P":
        extra, derivative = softplus(-pair @ w, -pair)
    else:
        if arm == "S":
            z = shuffled
        raw = z @ w
        radius = np.sqrt(raw ** 2 + 1e-6)
        v = radius - .001
        dv = (raw / radius)[:, None] * z
        if arm == "I":
            left, dl = softplus(1 - 10 * (u @ w), -10 * u)
            right, dr = softplus(1 + 10 * v, 10 * dv)
            extra, derivative = (left + right) / 2, (dl + dr) / 2
        else:
            extra, derivative = softplus(1 + 5 * (v - u @ w), 5 * (dv - u))
    return value + .1 * extra, grad + .1 * derivative


def fit(source, out):
    import scipy
    from scipy.optimize import minimize
    x, y, group, fold = read(source)
    out.mkdir()
    weights = np.zeros((len(ARMS), 4, x.shape[-1]))
    logits = np.full((len(ARMS), *y.shape), np.nan)
    records = []
    for k in range(4):
        train = fold != k
        data = design(x[train], y[train], k)
        require(not set(group[train]).intersection(group[~train]), "participant leakage")
        for i, arm in enumerate(ARMS):
            fit = minimize(objective, np.zeros(x.shape[-1]), args=(data, arm),
                           jac=True, method="L-BFGS-B",
                           options=dict(ftol=1e-12, gtol=1e-8, maxiter=100))
            rec = dict(fold=k, arm=arm, steps=fit.nit, objective=float(fit.fun),
                       grad_inf=float(abs(fit.jac).max()), converged=bool(fit.success),
                       train_targets=len(data[0]), train_dual=len(data[1]))
            print(rec, flush=True)
            require(fit.success and np.isfinite(fit.x).all(), str(fit.message))
            records.append(rec)
            weights[i, k] = fit.x
            logits[i, ~train] = (x[~train, :, 1] - x[~train, :, 0]) @ fit.x
    require(np.isfinite(logits).all(), "missing out-of-fold logits")
    np.savez(out / "fit.npz", weights=weights, logits=logits)
    dump(out / "seal.json", dict(data=digest(source / "seal.json"), fits=records,
          python=sys.version.split()[0], scipy=scipy.__version__, numpy=np.__version__,
          code=digest(Path(__file__)), output=digest(out / "fit.npz")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    fit(**vars(parser.parse_args()))
