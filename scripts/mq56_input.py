"""Label-free MQ56 replay of the pinned MQ55 origin and four-way observations.

python -B scripts/mq56_input.py BASE ARCHIVE GRID INPUT MQ55 NEW.json
Uses the outer training capture pointers from MQ55. Run from the repository root.
Reports only order, state projection, group and split checks. Never opens answers.
"""
import argparse
from pathlib import Path
import numpy as np

from mq8_data import digest, dump
from mq16_fit import require, load
from mq23_transfer import verify
from mq25_score import sign
from mq30_data import plan
from mq53_fit import align
from mq55_capture import jobs, settings, replay, MAP, WIDTH

PIN = "01eb17719937fb95acabba7d57a87c84ea4f9fb2894f841fd61e65822aa825d2"


def sealed(root):
    folder = root/"score"
    require(digest(folder/"seal.json") == PIN, "unexpected MQ55 scores")
    seal = load(folder/"seal.json")
    verify(folder, seal["files"])
    require(seal["layout"] == MAP and digest(root/"map/seal.json") == MAP, "layout fingerprint")
    for name, ref in seal["config"].items():
        require(digest(Path(__file__).parent/name) == ref, "implementation mismatch")
    return seal


def margins(v):
    """Red/blue signed log-odds. Shape is [row, question, placement]."""
    require(v.ndim == 4 and v.shape[1:] == (2, 4, 10) and np.isfinite(v).all(), "ten vocab scores")
    logits = np.logaddexp(v[..., 8], v[..., 9])-np.logaddexp(v[..., 6], v[..., 7])
    return (logits[..., ::2]-logits[..., 1::2])/2


def partition(meta, inputs, root, key):
    rows, ids, use, group, linked, _ = align(inputs, key, meta)
    geom = load(root/"map/rows.json")
    require([a["i"] for a in geom] == ids.tolist(), "order")
    valid = np.array([a["dy"] != 0 for a in geom])
    match = np.array([r["donor"] is not None for r in rows])
    require(valid.sum() == 404 and use[valid].all() and (valid & ~match).sum() == 5, "coverage")
    return dict(ids=ids, valid=valid, match=match, group=group, linked=linked,
                fold=meta[2][ids], part=meta[3][ids])


def read(key, base, archive, grid, inputs, root, meta, seal):
    data = partition(meta, inputs, root, key)
    ids, valid = data["ids"], data["valid"]
    captures = [(Path((root/(label+key[1]+".path")).read_text().strip()))
                for label in ("s", "t")]
    for j, path in enumerate(captures):
        require((path/"exit").read_text().strip() == "0" and
                digest(path/"run/seal.json") == seal["captures"][key][j], "capture")
    pilot, folder = (p/"run" for p in captures)
    requests = jobs(base, grid, inputs, root/"map", key, "train")
    require([q[0] for q in requests] == ids[valid].tolist(), "training alignment")
    scores = replay(folder, requests, key, "train", settings(archive, key), pilot)
    states = np.load(folder/"states.npy", mmap_mode="r", allow_pickle=False)
    proj = np.load(folder/"projection.npy", allow_pickle=False)
    require(states.shape == (404, 2, 4, WIDTH[key]) and proj.shape == (10, WIDTH[key]), "shape")
    error = float(np.max(abs(states.astype(float) @ proj.T-scores)))
    require(error < .005, "projection")
    with np.load(root/"score"/(key+".npz"), allow_pickle=False) as f:
        require(np.array_equal(ids, f["ids"]) and np.array_equal(valid, f["dy"] != 0), "score ids")
        h, raw, b = f["h"], f["raw"], f["B"]
    m = margins(scores)
    require(np.isin(h[valid], [-1, 1]).all() and
            np.array_equal(sign(m.transpose(0, 2, 1).reshape(-1, 4))*h[valid, None], raw[valid]),
            "position or color reversal")
    require((raw[~valid] == b[~valid, :1]).all(), "historical fallback")
    miss = ~data["match"][valid]
    require(np.array_equal(states[miss, 0], states[miss, 1]), "missing mismatches")
    # This order cancels prompt features invariant to exchanging the two rings.
    z = (states[:, :, ::2].astype(float)-states[:, :, 1::2].astype(float))/2
    return data | dict(h=h, BBh=b[:, 0], raw=raw[:, 0], x=z, m=m, error=error)


def audit(data):
    valid = data["valid"]
    f, g, l = (data[k][valid] for k in ("fold", "group", "linked"))
    folds = []
    for j in range(4):
        tr, te = f != j, f == j
        require(tr.any() and te.any() and all(set(x[tr]).isdisjoint(x[te]) for x in (g, l)),
                "fold overlap")
        folds.append(dict(fold=j, fit=int(tr.sum()), held=int(te.sum()),
                          matched_train=int(data["match"][valid][tr].sum()),
                          all_held=int((data["fold"] == j).sum())))
    return dict(n=len(f), components=len(set(g)), linked=len(set(l)),
                projection_max_error=data["error"], folds=folds)


def both(base, archive, grid, inputs, root):
    seal = sealed(root)
    meta = plan(base)
    pair = {key: read(key, base, archive, grid, inputs, root, meta, seal) for key in WIDTH}
    require(all(np.array_equal(pair["q4"][k], pair["q8"][k]) for k in
                ("ids", "h", "valid", "part", "fold", "group")), "backbone mismatch")
    return pair, {key: audit(data) for key, data in pair.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "archive", "grid", "inputs", "root", "output"):
        parser.add_argument(name, type=Path)
    args = vars(parser.parse_args())
    output = args.pop("output")
    _, report = both(**args)
    print(report)
    dump(output, report)
