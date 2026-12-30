"""Verify MQ158 against held-out predictions, normal equations and archived MQ16.

python -B scripts/mq158_replay.py MQ16_FOLDER FIT PIN NEW_JSON
Reconstruct NumPy kernels independently from the four views. No fitting here.
"""
import argparse
from pathlib import Path
import numpy as np
from mq8_data import digest, dump
from mq16_fit import load, require, MODES
from mq158_fit import MODELS, source, FIT, signature


def sealed(fit, pin):
    require(digest(fit/"seal.json") == pin, "unverified fitting output")
    meta = load(fit/"seal.json")
    require(meta["source"] == FIT and meta["code"] == signature(), "model or code changed")
    expected = {f"{m}{f}.npz" for m in MODELS for f in ("", ".0", ".1", ".2", ".3")}
    require(meta["files"].keys() == expected, "incomplete fit")
    for f, sha in meta["files"].items():
        require(digest(fit/f) == sha, f)
    return meta


def gram_cache(x):
    signs = np.array([[1, 1, 1, 1], [1, -1, -1, 1],
                      [1, 1, -1, -1], [1, -1, 1, -1]])
    a = np.tensordot(signs/4, x, axes=(1, 0))
    blocks = [*x, *a, x[0]-x[1]]
    return [m@m.T for m in blocks]


def matrices(cache, tr):
    def norm(k):
        return k/k.diagonal()[tr].mean()

    def center(g):
        r = g[:, tr].mean(axis=1)
        return norm(g-r[None, :]-r[:, None]+r[tr].mean())

    a = sum(map(center, cache[:4]))/4
    e = center(cache[4])
    x, y, p, h = map(norm, cache[5:])
    parts = [e, x, y, p]
    b = sum(parts)/4
    j = norm(b*b)
    kernels = dict(multi=a, multi2=(a+norm(a*a))/2, split=b, split2=(b+j)/2,
                   P=p, E=e, X=x, Y=y, native=center(cache[0]), mirror=h,
                   EP=norm(p*e), XY=norm(y*x))
    kernels["no_XY"] = (p+kernels["EP"])/2
    kernels["no_EP"] = (p+kernels["XY"])/2
    for name, u, v, w in [("body", p, x, y), ("axis_X", x, y, p), ("axis_Y", y, p, x)]:
        kernels[name] = u*.5+norm(u*e)*.25+norm(v*w)*.25
    # Project by permutation characters, independent of the expanded formula.
    s = (b*b).diagonal()[tr].mean()
    projected = np.zeros_like(b)
    for r1, r2 in ((1, 1), (-1, 1), (-1, -1), (1, -1)):
        g = (e+r1*x+r2*y+r1*r2*p)*.25
        projected += r1*r2*(g+g*g/s)
    kernels["projected"] = norm(projected)
    return kernels


def verify_model(views, folds, labels, folder, model, original):
    cache = gram_cache(views)
    with np.load(folder/f"{model}.npz", allow_pickle=False) as bank:
        margins = dict(bank)
    delta = dict(normal=0., score=0., original=float(abs(margins["native"]-original).max()))
    np.testing.assert_array_equal(np.sign(margins["native"]), np.sign(original))
    for f in range(4):
        tr = folds != f
        mats = matrices(cache, tr)
        require(len(mats) == 18 and margins.keys() == mats.keys(), "readouts")
        with np.load(folder/f"{model}.{f}.npz", allow_pickle=False) as coefs:
            require(set(coefs) == set(mats), "head mismatch")
            for name, k in mats.items():
                state = coefs[name]
                require(state.shape == (int(tr.sum())+1,) and np.isfinite(state).all(), "dual")
                w, b = state[:-1], state[-1]
                if name in ("native", "E", "multi", "multi2", "split", "split2"):
                    require(abs(w.sum()) < 1.e-8, "nonzero intercept gradient")
                else:
                    require(b == 0, "unexpected intercept")
                yhat = k[:, tr] @ w + b
                delta["normal"] = max(delta["normal"], float(abs(yhat[tr]+w-labels[tr]).max()))
                pred = margins[name][~tr]
                delta["score"] = max(delta["score"], float(abs(yhat[~tr]-pred).max()))
                np.testing.assert_array_equal(np.sign(yhat[~tr]), np.sign(pred))
    require(max(delta.values()) < 1e-8 and all(np.isfinite(v).all() for v in margins.values()),
            "unverified replay")
    return dict(max_absolute_error=delta, identical_decisions=len(margins)*len(labels))


def main(root, fit, pin, output):
    sealed(fit, pin)
    _, _, y, folds, experiments, _ = source(root)
    rows = {}
    for m, name in MODELS.items():
        h = experiments[name][0]
        views = np.stack([h[MODES.index(t), :, 1] for t in ("native", "h", "r", "v")]).astype(float)
        path = root/"fit"/(name+".margins.npz")
        require(digest(path) == load(root/"fit/seal.json")["files"][path.name], "MQ16 margins")
        with np.load(path, allow_pickle=False) as original:
            rows[m] = verify_model(views, folds, y, fit, m, original["late"])
        print(m, rows[m], flush=True)
    dump(output, dict(fit=pin, models=rows, verifier=digest(Path(__file__))))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("fit", type=Path)
    ap.add_argument("pin")
    ap.add_argument("output", type=Path)
    main(**vars(ap.parse_args()))
