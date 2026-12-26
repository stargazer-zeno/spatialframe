"""Run five matched training-only linear fits on sealed MQ16 features.

Usage: python -B scripts/mq19_fit.py MQ16 NEW_DIRECTORY. Writes private
OOF margins, weights, fold metadata, provenance and solver diagnostics.
No held-out label or companion image enters a fitted function or a query.
"""
import argparse
from pathlib import Path
import sys
import time

import numpy as np

from mq8_data import dump, digest
from mq16_fit import require, verify
from mq16_features import MODES, SEED
from mq16_score import pairs

ARMS = ("dual", "center", "weight", "gap", "shuffle")


def match(rows, parts, target):
    """Two training-only matchings with identical endpoints and part counts."""
    prompts = [(r['question'], tuple(r['options'])) for r in rows]
    ix = pairs(rows, target)
    alt = ix.copy()
    require(len(np.unique(ix)) == ix.size, "reused endpoint")
    for part in sorted(set(parts)):
        ids = [j for j, (a, b) in enumerate(ix) if parts[a] == part]
        if not ids:
            continue
        ids.sort(key=lambda j: prompts[ix[j, 0]])
        keys = [prompts[ix[j, 0]] for j in ids]
        width = max(keys.count(k) for k in set(keys))
        alt[ids, 1] = np.roll(ix[ids, 1], width)
        n = sum(prompts[alt[j, 0]] == prompts[alt[j, 1]] for j in ids)
        require(n == max(2 * width - len(ids), 0), "unexpected shuffle overlap")
    require(np.array_equal(np.sort(ix, axis=0), np.sort(alt, axis=0)), "endpoint change")
    require(np.array_equal(parts[alt[:, 0]], parts[alt[:, 1]]), "part mismatch")
    return ix, alt, sum(prompts[i] == prompts[j] for i, j in alt)


def transform(e, pairs_ix, mode, inverse=False):
    """Apply A or A^-1 to a vector or to each column. A acts only on mean residuals."""
    if mode not in ARMS:
        raise ValueError("unknown arm")
    if mode == "dual":
        return e.copy()
    a, b = pairs_ix.T
    result = np.array(e, dtype=float)
    scale = 1 + len(a) / len(e)
    if mode == "weight":
        result[pairs_ix.ravel()] *= 2 / 3 if inverse else 1.5
    else:
        sign = -1 if mode == "gap" else 1
        component = (e[a] + sign * e[b]) / 2
        # P is an orthogonal projection since no training index occurs twice.
        delta = -0.5 * component if inverse else component
        result[a] += delta
        result[b] += sign * delta
    return result * scale if inverse else result / scale


def fit(first, second, y, matches):
    """Dual solve using the same 2N by 2N Gram matrix for every training arm."""
    n = len(y)
    require(first.shape == second.shape and first.shape[0] == n, "bad views")
    m, d = (first + second) / 2, (first - second) / 2
    mu = m.mean(0)
    x = np.vstack([m - mu, d])
    s2 = np.sum(x[:n] ** 2) / n
    require(s2 > 0 and np.isfinite(s2), "degenerate mean features")
    g = (x @ x.T) / s2
    g[n:, n:] += np.eye(n)
    # Second column is the free intercept direction, absent in half-differences.
    rhs = np.zeros((2 * n, 2))
    rhs[:n, 0], rhs[:n, 1] = y, 1
    heads, errors = {}, {}
    for name in ARMS:
        ix = matches[1 if name == "shuffle" else 0]
        system = g.copy()
        system[:n, :n] += transform(np.eye(n), ix, name, inverse=True)
        u, v = np.linalg.solve(system, rhs).T
        b = u[:n].sum() / v[:n].sum()
        w = x.T @ (u - b * v) / s2
        bias = b - mu @ w
        # Check both original normal equations, including the unpenalized intercept.
        weighted = transform(m @ w + bias - y, ix, name)
        residual = m.T @ weighted + d.T @ (d @ w) + s2 * w
        err = max(abs(weighted.sum()), np.linalg.norm(residual) / np.sqrt(s2))
        require(np.isfinite(err) and err < 1e-7, "solver residual")
        heads[name] = np.r_[w, bias]
        errors[name] = float(err)
    return heads, errors


def learn(first, second, y, rows, parts, train):
    """Form training groups after slicing the data, before consulting validation rows."""
    ids = np.flatnonzero(train)
    ix, alt, retained = match([rows[i] for i in ids], parts[ids], y[ids])
    heads, errors = fit(first[ids], second[ids], y[ids], (ix, alt))
    return heads, dict(n=len(ids), k=len(ix), retained=retained, max_error=max(errors.values()))


def experiment(base, dest):
    start = time.monotonic()
    rows, idx, y, folds, sources, _ = verify(base)
    parts = np.array([r['part'] for r in idx])
    dest.mkdir()
    metadata = dict(seed=SEED, python=sys.version.split()[0], numpy=np.__version__,
                    code=digest(Path(__file__)), plan=digest(base/'plan/seal.json'),
                    sources={}, fits={}, files={})
    for model, (h, *rest) in sources.items():
        metadata['sources'][model] = digest(base/model/'seal.json')
        first, second = [h[MODES.index(mode), :, -1].astype(float) for mode in ('native', 'swap')]
        values = {name: np.full((len(y), 2), np.nan) for name in ARMS}
        weights = {}
        stats = []
        for k in range(4):
            heads, info = learn(first, second, y, rows, parts, folds != k)
            stats.append(info)
            for name, coef in heads.items():
                weights[f"{k}_{name}"] = coef
                for j, view in enumerate((first, second)):
                    values[name][folds == k, j] = view[folds == k] @ coef[:-1] + coef[-1]
        metadata['fits'][model] = stats
        for label, arrays in [('scores', values), ('weights', weights)]:
            require(all(np.isfinite(v).all() for v in arrays.values()), 'incomplete fit')
            path = dest / f"{model}.{label}.npz"
            np.savez(path, **arrays)
            metadata["files"][path.name] = digest(path)
        print(model, stats, round(time.monotonic() - start, 2), flush=True)
    metadata['seconds'] = time.monotonic() - start
    dump(dest/'seal.json', metadata)
    print(dest/'seal.json')


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('base', type=Path)
    parser.add_argument('dest', type=Path)
    args = parser.parse_args()
    experiment(args.base, args.dest)
