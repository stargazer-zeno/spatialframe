"""Fit source-only G, E, U, Y and J and seal blind decisions.

python -B scripts/mq61_fit.py INPUT NEW. No target labels or historical
predictions are used. Each held noun is excluded from normalization and fit.
"""
import argparse
from pathlib import Path
import numpy as np

from mq8_data import digest, dump
from mq16_fit import require, load
from mq23_transfer import verify
from mq25_score import sign
from mq50_loss import contrast
import mq61_data
from mq61_data import KEYS, PROTOCOL

METHODS = ("G", "E", "U", "F", "Y", "J", "P")


def robust(z, t, ref):
    """Maximize the concave dual over the mass on h=+1; bound its gap."""
    groups = [ref == k for k in (-1, 1)]
    require(all(g.any() for g in groups), "missing orientation")
    def solve(q):
        w = sum(prob*g/g.sum() for prob, g in zip((1-q, q), groups))
        mat = (z.T*w) @ z + .1*np.eye(z.shape[1])
        v = np.linalg.solve(mat, z.T @ (w*t))
        loss = (z @ v-t)**2
        a, b = (float(loss[g].mean()) for g in groups)
        return v, a, b
    lo, hi = 0., 1.
    for _ in range(60):
        q = (lo+hi)/2
        v, a, b = solve(q)
        if b > a:
            lo = q
        else:
            hi = q
    q = (lo+hi)/2
    v, a, b = solve(q)
    gap = max(a, b) - (1-q)*a - q*b
    require(abs(gap) < 1e-9, "worst group duality gap")
    return v, dict(mass=q, risks=[a, b], gap=gap)


def learn(x, y, ref, h):
    require(x.ndim == 2 and np.isfinite(x).all() and y.shape == h.shape == ref.shape == (len(x),)
            and np.isin([y, ref, h], [-1, 1]).all(), "fit data")
    scale = np.sqrt((x*x).mean(axis=0))
    scale[scale < 1e-12] = 1.
    z = x/scale
    t = y*ref
    def ridge(b, w):
        return np.linalg.solve((z.T*w) @ z+.1*np.eye(z.shape[1]), z.T @ (w*b))
    uniform = np.full(len(x), 1./len(x))
    balanced = sum(.5*(ref == k)/sum(ref == k) for k in (-1, 1))
    g, cert = robust(z, t, ref)
    raw = dict(G=g, E=ridge(t, uniform), U=ridge(t, balanced), Y=ridge(y, uniform),
               J=ridge(y*h, uniform))
    return {k: v/scale for k, v in raw.items()}, cert


def predict(x, h, conf, weights):
    require(x.shape[0] == len(h) == len(conf) and np.isin(h, [-1, 1]).all(), "paired only")
    out = {k: sign(x @ v)*(1 if k == "Y" else h) for k, v in weights.items()}
    return dict(out, F=sign(x[:, -1])*h, P=sign(conf))


def route(pred, state, direct):
    both = state == 3
    require(np.isin(state, [-1, 0, 1, 2, 3]).all() and direct.shape == state.shape, "fallback")
    result = {"D": direct}
    for k in METHODS:
        a = np.where(abs(state) == 1, state, direct)
        a[both] = pred[k]
        if k == "P":
            tie = both & (a == 0)
            a[tie] = direct[tie]
        result[k] = a
    return result


def features(z):
    x = contrast(z)
    np.testing.assert_allclose(x, -contrast(z[:, ::-1]), atol=1e-10, rtol=0)
    return x


def fit(train, key):
    x = features(train[key])
    y, ref, h, names = (train[k] for k in ("y", "ref", "h", "noun"))
    out = {k: np.zeros(len(x), dtype=int) for k in METHODS}
    done = np.zeros(len(x), dtype=int)
    record = []
    for s in sorted(set(names)):
        test = names == s
        used = ~test
        require(set(train["sha"][used]).isdisjoint(train["sha"][test]), "shared photo")
        weights, cert = learn(x[used], y[used], ref[used], h[used])
        pred = predict(x[test], h[test], train["conf"][test], weights)
        for k in METHODS:
            out[k][test] = pred[k]
        done[test] += 1
        record.append(dict(noun=str(s), train=int(used.sum()), test=int(test.sum()), **cert,
                           weights={k: a.tolist() for k, a in weights.items()}))
    require((done == 1).all(), "fold coverage")
    weights, cert = learn(x, y, ref, h)
    return out, weights, dict(full=cert, folds=record)


def predict_target(data, weights, key):
    z = data[key+"_choice"]
    direct = sign(((z[:, 0, 1]-z[:, 0, 0])-(z[:, 1, 1]-z[:, 1, 0]))/2)
    both = data["state"] == 3
    x, h, conf = features(data[key][both]), data["h"][both], data["conf"][both]
    a, b = predict(x, h, conf, weights), predict(-x, -h, conf, weights)
    for k in METHODS:
        require(np.array_equal(a[k], -b[k] if k == "Y" else b[k]), "swap parity")
    return route(a, data["state"], direct)


def run(folder, out):
    seal = load(folder/"seal.json")
    require(seal["code"] == digest(Path(mq61_data.__file__)) and
            seal["protocol"] == digest(PROTOCOL), "input version")
    verify(folder, {f: seal["files"][f] for f in ("train.npz", "target.npz", "audit.json")})
    out.mkdir()
    with np.load(folder/"train.npz", allow_pickle=False) as train:
        train = dict(train)
    params = {}
    for key in KEYS:
        pred, params[key], rec = fit(train, key)
        np.savez(out/(key+"_source.npz"), **pred)
        np.savez(out/(key+"_params.npz"), **params[key])
        dump(out/(key+"_fit.json"), rec)
        print(key, len(rec["folds"]), "held nouns", rec["full"])
    dump(out/"models.json", {p.name: digest(p) for p in out.iterdir()})
    with np.load(folder/"target.npz", allow_pickle=False) as test:
        for key in KEYS:
            result = predict_target(test, params[key], key)
            np.savez(out/(key+"_target.npz"), **result)
            print(key, len(result["G"]), "predictions")
    dump(out/"seal.json", dict(inputs=digest(folder/"seal.json"), code=digest(Path(__file__)),
                               files={p.name: digest(p) for p in out.iterdir()}))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("out", type=Path)
    run(**vars(cli.parse_args()))
