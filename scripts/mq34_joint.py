"""Read frozen hand-only weights, reconstruct marker evidence and decide, without gold.

Used by mq34_score. Both models and all four versions must replay before scoring.
"""
import numpy as np

from mq8_data import digest, checked
from mq16_fit import load, require
from mq23_transfer import verify
from mq25_data import MODELS
from mq25_score import sign
from mq29_heads import CELLS
from mq30_fit import FUSIONS, identity
from mq34_views import settings, specifications, fingerprint, margins

FIT = "c22363d11f6c800dc8d7e188f44af457d6b0ea8cbc08d954d7b2473c02eba79b"
METHODS = ("H", *FUSIONS)


def frozen(folder, key):
    verify(folder, {"seal.json": FIT})
    seal = load(folder/"seal.json")
    require(seal["sources"] == identity() and seal["models"] == MODELS, "frozen source")
    files = [key+".npz", key+"_params.npz"]
    verify(folder, {f: seal["files"][f] for f in files})
    with np.load(folder/files[0], allow_pickle=False) as data:
        values = {n: data[n] for n in ("index", "marked", "H", *FUSIONS)}
    with np.load(folder/files[1], allow_pickle=False) as data:
        return values, dict(data)


def decide(s, a, u, h, folds, weights):
    """Independent scalar application of the four pre-fit formulas; no refit."""
    n = len(h)
    require(h.shape == folds.shape == (n,) and np.isin(h, [-1, 0, 1]).all()
            and np.isin(folds, range(4)).all(), "fold or candidate")
    require(all(v.shape == (n, 2) and np.isfinite(v).all() for v in (s, a, u))
            and not u[h == 0].any(), "malformed evidence")
    base = np.repeat(sign(s.mean(axis=1))[:, None], 4, axis=1).astype(np.int8)
    out = {k: base.copy() for k in METHODS}
    for r in np.flatnonzero(h):
        side = h[r]
        for cell, (i, j) in enumerate(CELLS):
            inputs = dict(M=(s[r, i], side*u[r, j]), SA=(s[r, i], a[r, j]),
                          BBh=(side*u[r, 0], side*u[r, 1], side), fixed=(s[r, i], -u[r, j]))
            for name, x in inputs.items():
                w = weights[f"fold{folds[r]}_{name}"][cell]
                require(len(w) == len(x)+1 and np.isfinite(w).all(), "wrong head")
                out[name][r, cell] = sign(sum(b*v for b, v in zip(w, x))+w[-1])
    return out


def reconstruct(archive, key, public, idx, indices):
    settings(archive, key)
    jobs = checked(archive, "public.jsonl", "inputs.seal.json")
    areas, tools = [checked(archive, f+".jsonl", "pose.seal.json") for f in ("regions", "teacher")]
    require(len(jobs) == len(areas) == len(tools) == 264, "source rows")
    lookup = {r["id"]: (r, p, t) for r, p, t in zip(jobs, areas, tools)}
    require(len(lookup) == len(jobs) and
            [j for j, r in enumerate(idx) if r["part"] == "hand" and r["id"] in lookup]
            == indices.tolist(), "intersection mismatch")
    raw = {}
    for rec in checked(archive/key, "logits.jsonl", "seal.json"):
        name = rec["view"]
        if name.startswith(("choice", "act")):
            ident = rec["id"], name
            require(ident not in raw and rec["id"] == rec["image_id"], "source binding")
            raw[ident] = rec
    native, action, order = [], [], []
    for i in indices:
        name = idx[i]["id"]
        job, p, t = lookup[name]
        require(name == p["id"] == t["id"] and
                all(job[field] == public[i][field] for field in ("sha", "question", "options")),
                "source prompt mismatch")
        req, mapping = specifications(public[i], "hand", {"hand": p["points"]})
        scores = {}
        for spec in req:
            old = spec[0] if spec[2] is None else "act"+str(spec[3])
            rec = raw[name, old]
            require(rec["prompt_sha"] == fingerprint(i, spec)["prompt_sha"], "prompt changed")
            scores[spec[0]] = rec["scores"]
        a, u = margins(req, mapping, scores)
        left = t["left_index"]
        require((left in (0, 1) and bool(p["points"])) or
                (left is None and not p["points"]), "invalid order")
        native.append(a)
        action.append(u["hand"])
        order.append(0 if left is None else 1-2*left)
    return np.array(native), np.array(action), np.array(order)


def apply(data, weights, indices, folds, a, u, h):
    where = np.searchsorted(data["index"], indices)
    require(np.array_equal(data["index"][where], indices), "index drift")
    decisions = decide(data["H"][where], a, u, h, folds[indices], weights)
    return dict(index=indices, h=h, **decisions)


def replay_hands(archive, previous, fit, public, idx, folds, key):
    from mq30_data import prior
    data, weights = frozen(fit, key)
    indices = data["index"][data["marked"]]
    a, u, h = reconstruct(archive, key, public, idx, indices)
    ref = prior(previous, key, idx)
    for v, source in zip((indices, a, u, h), ref):
        np.testing.assert_allclose(v, source, rtol=0, atol=1e-12)
    result = apply(data, weights, indices, folds, a, u, h)
    for k in FUSIONS:
        require(np.array_equal(result[k], data[k]), "decision mismatch "+k)
    return result
