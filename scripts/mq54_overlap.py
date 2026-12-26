"""Compare frozen MQ53 decisions to BBh and replay held-out swaps locally.

python -B scripts/mq54_overlap.py BASE MQ53_ROOT NEW.json
Output contains counts only. Same already exposed training rows, no fits.
"""
import argparse
from pathlib import Path
import numpy as np

from mq8_data import digest, dump
from mq16_fit import load, require
from mq23_transfer import verify
from mq25_score import sign
from mq30_data import plan, labels, LOWER
from mq53_fit import align, WIDTH
from mq53_score import validate
from mq53_verify import replace

FIT = "a8b78f834db5d540ef4c4c9f8b65097b0b46d5edac9a40c111cde1e4df545ce4"


def table(x, y):
    """Cross two boolean vectors, with aligned, exhaustive cells."""
    require(x.shape == y.shape and x.ndim == 1 and x.dtype == y.dtype == bool, "binary masks")
    return dict(both=int((x & y).sum()), first=int((x & ~y).sum()),
                second=int((~x & y).sum()), neither=int((~x & ~y).sum()))


def replay(root, meta, gold, key):
    path = root/"fit"
    rows, ids, use, group, linked, _ = align(root/"input", key, meta)
    with np.load(path/(key+".npz"), allow_pickle=False) as data:
        require(np.array_equal(ids, data["ids"]), "order")
        h, q, b, direct = (data[k] for k in ("h", "response", "BBh", "H"))
    raw = Path((root/("t"+key[1]+".path")).read_text().strip())/"run"
    require(digest(raw/"seal.json") == load(path/"seal.json")["captures"][key][1], "capture")
    verify(raw, load(raw/"seal.json")["files"])
    require(load(raw/"config.json")["ids"] == ids[use].tolist(), "capture order")
    a, n, w = np.load(raw/"slots.npy", allow_pickle=False).transpose(1, 0, 2, 3)[:3]
    contrast = lambda d: (d[:, 1]-d[:, 0])-(n[:, 1]-n[:, 0])
    heads = load(path/(key+"_heads.json"))
    beta = np.array([heads[f"f{f}_response"]["beta"] for f in meta[2][ids[use]]])
    def classify(matrix):
        v = direct.copy()
        v[use] = h[use]*sign((contrast(matrix)*beta).sum(1))
        return v
    require(np.array_equal(q, classify(a)), "original replay")
    other = classify(w)
    y = gold[ids]
    prev = Path(__file__).resolve().parents[1]/"reports/mq53_ground/verify.json"
    require(replace(q, other, y, group, linked) == load(prev)[key]["swap"]["all"], "swap replay")
    return ids, dict(local_win=(q == y) & (b != y), marker_win=(q != y) & (b == y),
                     content_win=(q == y) & (other != y), content_loss=(q != y) & (other == y),
                     marker_over_direct=(b == y) & (direct != y),
                     direct_over_marker=(b != y) & (direct == y))


def run(base, root, output):
    require(digest(root/"fit/seal.json") == FIT, "fit fingerprint")
    validate(root/"fit")
    meta = plan(base)
    gold = labels(meta[1], ("hand",))+labels(meta[1], LOWER)
    (i, a), (j, b) = (replay(root, meta, gold, k) for k in WIDTH)
    require(np.array_equal(i, j), "model alignment")
    report = {"across": {k: table(a[k], b[k]) for k in a}}
    for name, v in (("q4", a), ("q8", b), ("joint", {k: a[k] & b[k] for k in a})):
        report[name] = {k: table(v[k], v[c]) for k, c in (
            ("local_win", "content_win"), ("marker_win", "content_loss"))}
    print(report)
    dump(output, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("base", "root", "output"):
        parser.add_argument(arg, type=Path)
    run(**vars(parser.parse_args()))
