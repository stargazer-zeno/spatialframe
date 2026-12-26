"""Freeze reliability scores, route decisions and replay checks before scoring MQ67.

python -B scripts/mq67_predict.py BASE ARCHIVE GRID INPUT MQ54 MQ55 MQ66 ROOT
Inputs are the MQ16, MQ8, MQ51/capture, MQ53/input and three run folders.
"""
import argparse
from pathlib import Path

import numpy as np
from mq8_data import dump, digest
from mq16_fit import require, load
from mq23_transfer import verify
from mq25_score import sign
from mq56_input import both
from mq61_score import array

PROTOCOL = Path(__file__).resolve().parents[1]/"reports/mq67_trust/protocol.md"
PINS = {"score": "0daeaa91c4b361a0ac1c0e99210c81cf96faf1a68c0d7aec793cb4a0502664e0",
        "predictions": "f5fd625320d9f02792175fb0c6bae079162803b22d72c45a462afa24b1f8b1be"}
ARM = dict(M=2, Q=4, P=4, I=8, Z=8, R=2)
PART = ("hand", "foot", "leg")
SEED = 20261226


def evidence(matrix, part):
    n = len(part)
    require(matrix.shape == (n, 4) and np.isfinite(matrix).all() and
            np.isin(part, PART).all(), "condition axes")
    rng = np.random.default_rng(SEED)
    random = rng.random(n)
    src = np.empty(n, dtype=int)
    for p in PART:
        idx = rng.permutation(np.flatnonzero(part == p))
        src[idx] = np.roll(idx, 1)
    require((src != np.arange(n)).all(), "singleton stratum")
    a, b, c, d = matrix.T
    s = sign(a)
    return dict(M=abs(a), Q=s*(a-b), P=s*(a-c), I=s*(a-b-c+d),
                Z=s*(a-c-(b-d)[src]), R=random), src


def order(x, random):
    return np.lexsort((random, -x))


def freeze(d, earlier, later, low, old):
    ids, move = d["ids"], d["valid"]
    for hist in (earlier, later):
        require(np.array_equal(ids, hist["ids"]) and np.array_equal(d["h"], hist["h"]),
                "changes in ids or pose")
    use = move & d["match"]
    require(use.sum() == 399 and move.sum() == 404, "eligibility")
    subset = move & (d["part"] != "hand")
    ix = np.searchsorted(low, ids[subset])
    require(np.array_equal(low[ix], ids[subset]), "lower ids")
    raw = later["raw"]
    signed = d["m"].transpose(0, 2, 1).reshape(-1, 4)*d["h"][move, None]
    require(np.array_equal(sign(signed), raw[move]), "body signs")
    mat = signed[d["match"][move]]
    part = d["part"][use]
    values, src = evidence(mat, part)
    ranking = np.stack([order(values[k], values["R"]) for k in ARM])
    base = np.where(move, raw[:, 0], earlier["raw"][:, 0])
    proposals = {"base": base}
    for key, x in (("direct", earlier["H"]), ("B", later["B"])):
        proposals[key] = np.where(use, x[:, 0], base)
    top = len(mat)*3//4
    for key, rows in zip(ARM, ranking):
        out = base.copy()
        ix_drop = np.flatnonzero(use)[rows[top:]]
        out[ix_drop] = proposals["direct"][ix_drop]
        proposals[key] = out
    stats = dict(drift=(earlier["raw"][move, :2] != raw[move, :2]).sum(0).tolist(),
                 lower_drift=int(sum(old["F"][ix] != raw[subset, 0])),
                 n=int(use.sum()), linked=len(set(d["linked"][use])),
                 sizes={k: int(sum(part == k)) for k in PART})
    return dict(ids=ids, use=use, part=part, linked=d["linked"][use], matrix=mat,
                src=src, scores=np.stack(list(values.values())), ranking=ranking,
                **proposals), stats


def run(base, archive, grid, inputs, prev, source, lower, root):
    for path, key in ((prev, "score"), (lower, "predictions")):
        p = path/key
        require(digest(p/"seal.json") == PINS[key], "history changed")
        verify(p, load(p/"seal.json")["files"])
    data, audit = both(base, archive, grid, inputs, source)
    dest = root/"predictions"
    dest.mkdir()
    low = array(lower/"predictions/masks.npz")["ids"]
    for k, d in data.items():
        file = k+".npz"
        bank, summary = freeze(d, array(prev/"score"/file), array(source/"score"/file),
                               low, array(lower/"predictions"/file))
        audit[k].update(summary)
        print(k, summary)
        np.savez(dest/file, **bank)
    dump(dest/"seal.json", dict(code=digest(Path(__file__)), protocol=digest(PROTOCOL),
                                audit=audit, files={p.name: digest(p) for p in dest.iterdir()}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("base", "archive", "grid", "inputs", "prev", "source", "lower", "root"):
        parser.add_argument(arg, type=Path)
    run(**vars(parser.parse_args()))
