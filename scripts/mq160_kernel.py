"""Frozen rectangular kernels for MQ160. No fitted or query-batch statistics.

python -B scripts/mq160_kernel.py TRAIN16 PLAN PLAN_PIN FIT158 PIN158 NEW_JSON
Replay the selected original rows before extracting any new views.
"""
import argparse
from pathlib import Path

import numpy as np

from mq8_data import digest, dump
from mq16_fit import require, MODES, check_archive, load
from mq158_fit import MODELS, ORDER, FIT
from mq158_kernel import decompose
from mq158_replay import sealed

READS = ("body", "P", "native", "split2", "axis_X", "multi2")


def cross(reference, query):
    """Use train-only centering and trace factors, including those for product kernels."""
    t, q = np.asarray(reference, dtype=float), np.asarray(query, dtype=float)
    require(t.ndim == q.ndim == 3 and t.shape[0] == q.shape[0] == 4
            and t.shape[-1] == q.shape[-1] and len(t[0]) > 0 and len(q[0]) > 0
            and np.isfinite(t).all() and np.isfinite(q).all(), "views")

    def unit(k, diagonal):
        scale = diagonal.mean()
        require(np.isfinite(scale) and scale > 0, "scale")
        return k/scale, diagonal/scale

    def gram(a, b, center=False):
        if center:
            mu = a.mean(axis=0)
            a, b = a-mu, b-mu
        return unit(b@a.T, np.einsum("ij,ij->i", a, a))

    def product(a, b):
        return unit(a[0]*b[0], a[1]*b[1])[0]

    def quadratic(blocks):
        k, d = (sum(values)/4 for values in zip(*blocks))
        return (k+unit(k*k, d*d)[0])/2

    train, test = decompose(t), decompose(q)
    e, x, y, p = (gram(train[k], test[k], k == "E") for k in "EXYP")
    raw = [gram(a, b, True) for a, b in zip(t, q)]
    return dict(body=.5*p[0]+.25*(product(p, e)+product(x, y)), P=p[0],
                native=raw[0][0], axis_X=.5*x[0]+.25*(product(e, x)+product(p, y)),
                split2=quadratic((e, x, y, p)), multi2=quadratic(raw))


def scores(train, queries, weights):
    kernels = cross(train, queries)
    out = {}
    for name in READS:
        w = weights[name]
        require(w.shape == (train.shape[1]+1,) and np.isfinite(w).all(), "weight order")
        out[name] = kernels[name]@w[:-1]+w[-1]
    return out


def archive(root, model):
    info = load(root/"fit/seal.json")
    folder = root/MODELS[model]
    require(digest(root/"fit/seal.json") == FIT and digest(folder/"seal.json") ==
            info["sources"][MODELS[model]], "input identity")
    seal = root/"plan/seal.json"
    require(digest(seal) == info["inputs"], "archive split")
    h = check_archive(folder, MODELS[model], load(seal)["files"]["public.jsonl"])[0]
    return h[[MODES.index(k) for k in ORDER], :, 1], h[MODES.index("text"), :, 1]


def replay(root, plan, plan_pin, prior, pin, out):
    from mq8_data import checked
    require(digest(plan) == plan_pin, "cohort hash")
    job = load(plan)
    ids = np.array(job["ids"])
    folds = np.array([x["fold"] for x in checked(root/"plan", "index.jsonl", "seal.json")])
    np.testing.assert_array_equal(folds[ids], job["folds"])
    require(len(ids) == 223 and len(set(ids)) == len(ids), "job size")
    sealed(prior, pin)
    report = {}
    for m in MODELS:
        views, no_image = archive(root, m)
        with np.load(prior/(m+".npz")) as bank:
            ref = {k: bank[k] for k in READS}
        diff, text_abs = 0., 0.
        for f in range(4):
            tr = folds != f
            selected = ids[folds[ids] == f]
            require(tr.sum() == 804 and len(selected), "fold size")
            queries = np.concatenate([views[:, selected],
                                      np.repeat(no_image[None, selected], 4, axis=0)], axis=1)
            with np.load(prior/f"{m}.{f}.npz") as w:
                projected = scores(views[:, tr], queries, w)
            for k, values in projected.items():
                a, b = np.split(values, 2)
                np.testing.assert_array_equal(np.sign(a), np.sign(ref[k][selected]))
                diff = max(diff, float(abs(a-ref[k][selected]).max()))
                if k in ("P", "body", "axis_X"):
                    text_abs = max(text_abs, float(abs(b).max()))
        require(diff < 1e-8 and text_abs <= 1e-12, "frozen replay")
        report[m] = dict(signs=len(ids)*len(READS), max_abs=diff, repeated_text_max=text_abs)
        print(m, report[m], flush=True)
    dump(out, dict(original=report, plan=plan_pin, fit=pin, verifier=digest(Path(__file__))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "plan", "plan_pin", "prior", "pin", "out"):
        parser.add_argument(arg, type=str if arg.endswith("pin") else Path)
    replay(**vars(parser.parse_args()))
