"""MQ62 reduced-rank regression with training-only privileged responses.

python -B scripts/mq62_fit.py MQ61_INPUT STATES NEW
Records every training-fold head and the final source-only deployment weights.
"""
import argparse
from pathlib import Path
import numpy as np
from mq8_data import dump, digest
from mq16_fit import load, require
from mq23_transfer import verify
from mq25_score import sign
from mq50_loss import contrast
from mq61_data import KEYS, sealed
from mq61_score import array
from mq62_views import SOURCE, PROTOCOL
import mq62_extract

RANK = ("K", "Q", "S", "N")
METHODS = (*RANK, "A", "Y", "J")


def normalize(a):
    require(a.ndim == 2 and len(a) > 1 and np.isfinite(a).all(), "block")
    mu = a.mean(0)
    b = a-mu
    scale = np.linalg.norm(b)/np.sqrt(len(b))
    require(scale > 1e-12, "constant block")
    return b/scale, mu, scale


def permute(t, photo):
    require(len(set(photo)) == len(t) and set(t) == {-1, 1}, "unique inputs and two labels")
    perm = np.arange(len(t))
    for s in (-1, 1):
        idx = np.flatnonzero(t == s)
        require(len(idx) > 1, "singleton class")
        idx = idx[np.argsort(photo[idx])]
        perm[idx] = np.roll(idx, -1)
    require((t[perm] == t).all() and not (perm == np.arange(len(t))).any(), "conditional shift")
    return perm


def smoother(x):
    """Return (I+XX')^-1 and square root of the ridge hat matrix."""
    d, v = np.linalg.eigh(x @ x.T)
    d = np.maximum(d, 0)
    return (v/(1+d)) @ v.T, (v*np.sqrt(d/(1+d))) @ v.T


def reduced(t, teacher, root):
    """First column of Z vv' with v the leading right singular vector of root Z.

    Avoid forming a width-by-width matrix. Scaling v by -1 gives the same score.
    """
    gram = np.outer(t, t) + teacher @ teacher.T
    d, u = np.linalg.eigh(root @ gram @ root)
    require(d[-1] > 0 and d[-1]-d[-2] > 1e-10, "ambiguous leading space")
    r = root @ u[:, -1]/np.sqrt(d[-1])
    loading = float(t @ r)
    return (gram @ r)*loading, dict(energy=float(d[-1]), second=float(d[-2]), label=loading**2)


def train_heads(x, tag, margin, y, ref, h, photo):
    require(x.shape == tag.shape[:1]+tag.shape[2:] and tag.shape[1] == 2 and
            margin.shape == y.shape == h.shape == ref.shape == (len(x),) and
            np.isin([y, h, ref], [-1, 1]).all(), "training alignment")
    x, mu, scale = normalize(x)
    t = ref*y
    d = normalize((tag[:, 0]-tag[:, 1])/2)[0]
    blocks = dict(K=d, Q=d[permute(t, photo)], S=normalize(margin[:, None])[0],
                  N=normalize(tag.mean(1))[0])
    inv, root = smoother(x)
    w = x.T @ inv
    heads = dict(A=w @ t, J=w @ (y*h), Y=w @ y)
    record = {}
    for k, a in blocks.items():
        z, record[k] = reduced(t, a, root)
        heads[k] = w @ z
    require(all(np.isfinite(v).all() for v in heads.values()), "fitted weights")
    return dict(mu=mu, scale=scale, **heads), record


def apply(heads, x, h):
    require(np.isin(h, [-1, 1]).all() and h.shape == (len(x),), "paired positions")
    data = (x-heads["mu"])/heads["scale"]
    return {k: (1 if k == "Y" else h)*sign(data @ heads[k]) for k in METHODS}


def fit(src, states, key, out):
    x = states["clean"].astype(float).mean(1)
    colored = states["tag"].astype(float)
    margin = contrast(src[key])[:, -1]
    nouns = src["noun"]
    folds = sorted(set(nouns))
    held = {k: np.zeros(len(x)) for k in METHODS}
    seen, records, weights = np.zeros(len(x)), [], {}
    for j, noun in enumerate(folds+[None]):
        use = np.ones(len(x), bool) if noun is None else nouns != noun
        require(set(src["sha"][use]).isdisjoint(src["sha"][~use]), "shared photo")
        heads, rec = train_heads(x[use], colored[use], margin[use],
                                 *(src[k][use] for k in ("y", "ref", "h", "sha")))
        records.append(dict(noun=noun, n=int(use.sum()), diagnostics=rec))
        if noun is None:
            np.savez(out/(key+"_params.npz"), **heads)
        else:
            p = apply(heads, x[~use], src["h"][~use])
            for k in METHODS:
                held[k][~use] = p[k]
            seen[~use] += 1
            weights.update({f"fold{j}_{k}": v for k, v in heads.items()})
    require((seen == 1).all() and len(folds) == 50, "source folds")
    np.savez(out/(key+"_folds.npz"), **weights)
    np.savez(out/(key+"_held.npz"), **held)
    dump(out/(key+"_fit.json"), records)
    print(key, len(folds), "folds", records[-1]["diagnostics"]["K"], flush=True)


def run(folder, states, out):
    sealed(folder, SOURCE)
    meta = load(states/"seal.json")
    require(meta["code"] == digest(Path(mq62_extract.__file__)) and
            meta["protocol"] == digest(PROTOCOL), "states binding")
    verify(states, meta["files"])
    src = array(folder/"train.npz")
    out.mkdir()
    for k in KEYS:
        fit(src, array(states/(k+"_source.npz")), k, out)
    dump(out/"seal.json", dict(code=digest(Path(__file__)), protocol=digest(PROTOCOL),
        states=digest(states/"seal.json"), files={p.name: digest(p) for p in out.iterdir()}))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("folder", "states", "out"):
        cli.add_argument(k, type=Path)
    run(**vars(cli.parse_args()))
