"""Freeze MQ80 screen-order cues, controls and strata without opening answers.

python -B scripts/mq80_depth.py MQ79 CAPTURE NEW
Inputs are pinned training archives. Output contains directions and supports only.
"""
import argparse
from pathlib import Path

import numpy as np
from mq8_data import dump, digest
from mq61_score import array
from mq77_inputs import seal, load
from mq77_policy import require, sign
from mq79_axis import stable

PARENT = "6265e4f24735bbc0e161c6437ed963b0390f8ac014971a1990364f083e72d89e"
PLAN = "a7947a1023e55c94670810595adee592913a150ad28ba58f2a2cd0a457c14f06"
PROTOCOL = Path(__file__).resolve().parents[1]/"reports/mq80_depth/protocol.md"
CUES = ("C", "low", "head", "row", "shift", "local")


def controls(maps, centers):
    """Translate both windows together, or take the same rows off the two columns."""
    require(maps.ndim == 3 and maps.shape[0] == 2 and np.isfinite(maps).all(), "maps")
    _, h, w = maps.shape
    z = np.stack([maps[0], maps[1, :, ::-1]])
    r = max(1, round(.01 * min(w, h)))
    a, b = np.asarray(centers, dtype=float)
    require(0 <= a[0] < b[0] < w and 0 <= min(a[1], b[1]) <= max(a[1], b[1]) < h,
            "invalid centers")
    x, y = np.minimum(np.rint([a, b]).astype(int), [w-1, h-1]).T
    slabs = [z[:, max(0, k-r):k+r+1] for k in y]
    far = (np.abs(np.arange(w)[:, None] - x) > 2*r).all(axis=1)

    def contrast(cols):
        v = [np.median(s[:, :, c], axis=(1, 2)).astype(float) for s, c in zip(slabs, cols)]
        return v[1] - v[0]

    def patch(dx):
        return contrast([slice(max(0, k+dx-r), k+dx+r+1) for k in x])

    def vote(delta):
        return int(stable(*delta))

    raw = patch(0)
    offsets = sorted({round(j*w/8) for j in range(-4, 5)} - {0})
    valid = [k for k in offsets if x[0]+k >= r and x[1]+k+r < w and far[x+k].all()]
    shift = np.median([patch(k) for k in valid], axis=0) if valid else np.zeros(2)
    row = contrast([far, far]) if far.any() else np.zeros(2)
    residual = raw-row if far.any() else np.zeros(2)
    dx, dy = b-a
    return dict(C=vote(raw), low=int(sign(dy)), row=vote(row), local=vote(residual),
                shift=vote(shift), count=len(valid), camera=raw, disp=dy/h, span=dx/w,
                slope=dy/np.hypot(dx, dy), row_delta=row, shift_delta=shift)


def masks(d):
    ask = d["mult"] != 0
    common = ask & (d["C"] * d["low"] != 0)
    rev = common & (d["C"] != d["low"])
    controls = common & (d["row"] * d["shift"] != 0)
    return dict(request=ask, common=common, reverse=rev, same=common & ~rev,
                one=common & d["one"], multi=common & ~d["one"], rare=common & ~d["frequent"],
                triple=common & (d["head"] != 0), controls=controls,
                residual=common & (d["local"] != 0),
                **{k:common & (d["category"] == k) for k in np.unique(d["category"][ask])})


def inventory(d):
    def support(m):
        return dict(n=int(m.sum()), groups=len(np.unique(d["group"][m])))

    def describe(m):
        return dict(**support(m), cues={k:support(m & (d[k] != 0)) for k in CUES},
                    opposite={k:support(m & (d["C"]*d[k] == -1)) for k in CUES[1:]})

    return {k:describe(m) for k, m in masks(d).items()}


def run(root, capture, out):
    require(digest(PROTOCOL) == PLAN, "plan")
    parent = seal(root/"decisions", PARENT)
    seal(root/"data", parent["data"])
    seal(capture, parent["capture"])
    prior = array(root/"decisions/decisions.npz")
    meta = array(root/"data/meta.npz")
    pairs = load(root/"data/pair.json")
    photos = load(root/"data/images.json")
    ix = prior["ix"]
    require(len(pairs) == len(ix) == len(photos) == len(set(ix)) == 91, "scope")
    rows = []
    for j, (p, im) in enumerate(zip(pairs, photos)):
        maps = np.load(capture/"maps"/f"{j}.npy", allow_pickle=False)
        require(p["i"] == ix[j] and maps.shape == (2, *im["size"][::-1]), "alignment")
        rows.append(controls(maps, p["centers"]))
    d = {k:np.array([r[k] for r in rows]) for k in rows[0]}
    for cue, orig in [("C", "Craw"), ("camera", "camera")]:
        np.testing.assert_array_equal(d[cue], prior[orig])
    np.testing.assert_array_equal(d["low"], sign(prior["vertical"]))
    d.update(group=meta["group"][ix], part=meta["part"][ix], head=prior["headraw"],
             mult=prior["polarity"]*prior["h"], ix=ix, one=prior["one"],
             frequent=prior["frequent"], category=prior["category"])
    audit = inventory(d)
    require(audit["request"]["n"] == 67, "requests")
    out.mkdir()
    np.savez(out/"cues.npz", **d)
    dump(out/"support.json", audit)
    dump(out/"seal.json", dict(parent=PARENT, plan=PLAN, code=digest(Path(__file__)),
         files={f.name:digest(f) for f in out.iterdir()}))
    for k, v in audit.items():
        print(k, v["n"], v["groups"], {k:b["groups"] for k,b in v["opposite"].items()})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "capture", "out"):
        cli.add_argument(arg, type=Path)
    run(**vars(cli.parse_args()))
