"""Verify MQ48/49 lower-limb inputs, geometry and logits before scheduling.

python -B scripts/mq65_data.py BASE MQ8 FIT FIRST SECOND CAP RESP CROSS ROOT
No answers. Store only first-view scores and indices in the scheduling files.
"""
import argparse
from pathlib import Path
import numpy as np

from mq8_data import digest, dump
from mq16_fit import require, load
from mq23_transfer import verify
from mq30_data import plan, components
from mq33_inputs import image
from mq34_views import lower, render
from mq46_switch import inputs, prepare
from mq49_cross import PINS
from mq61_score import array

CROSS = "2b6bdd7d23a1801d407304fb0311260fae5ddd8f991d75dd7590a002cc875146"
PROTOCOL = Path(__file__).resolve().parents[1]/"reports/mq65_second/protocol.md"
KEYS = ("q4", "q8")
MODES = ("hash", "red", "blue")


def seal(out, code, **values):
    dump(out/"seal.json", dict(code=digest(Path(code)), protocol=digest(PROTOCOL),
         files={p.name: digest(p) for p in out.iterdir()}, **values))


def check(path, module):
    s = load(path/"seal.json")
    require(s["protocol"] == digest(PROTOCOL) and s["code"] == digest(Path(module.__file__)), "code")
    verify(path, s["files"])
    return s


def different(im, requests, slots):
    f, q = slots["frame"], slots["question"]
    if f is None or q is None or f == q:
        return False
    specs = {r[0]: r for r in requests}
    changed = []
    for color in (0, 1):
        a, b = [specs[f"act{slot}_{color}"] for slot in (f, q)]
        require(a[1] == b[1] and a[3] == b[3] == color, "mismatched questions")
        changed.append(render(im, a).tobytes() != render(im, b).tobytes())
    return all(changed)


def first(sha, scores, h, mode):
    require(mode in MODES and scores.shape == (len(h), 2) and len(h) == len(sha), "first")
    j = np.array([int(s[-1], 16) % 2 if mode == "hash" else int(mode == "blue") for s in sha])
    keep = np.flatnonzero(h)
    return dict(sha=sha[keep], j=j[keep], ix=keep, score=scores[keep, j[keep]]*h[keep])


def run(base, archive, fit, first_run, second, cap, resp, cross, root):
    folder = resp/"blind"
    verify(folder, {"seal.json": PINS["lower"]})
    verify(cross, {"seal.json": CROSS})
    verify(cross, load(cross/"seal.json")["files"])
    public, idx, folds, parts = plan(base)
    kind, raw = inputs(folder, base, archive, public, idx, [cap, resp/"q4", resp/"q8"],
                       [first_run, second], None)
    require(kind == "lower", "cohort")
    control = prepare(fit, folder, archive, public, idx, folds, parts, kind, raw)
    mode, jobs = lower(first_run, second, cap, public, idx)
    ids = raw[0]
    require(mode == "full" and len(ids) == 369 and list(ids) == [v[0] for v in jobs], "order")
    sha = np.array([public[i]["sha"] for i in ids])
    require(len(set(sha)) == 369, "duplicate")
    changed = np.array([different(image(im), req, slots) if None not in slots.values() else False
                        for _, im, req, slots in jobs])
    out = root/"data"
    out.mkdir()
    common = dict(sha=sha, ids=ids, changed=changed, part=parts[ids], group=components(public, idx)[ids])
    for key in KEYS:
        scores = {}
        for scene, name in (("frame", "h"), ("question", "g")):
            native, u, order = raw[1][key][scene]
            np.testing.assert_array_equal(common.setdefault(name, order), order)
            np.testing.assert_array_equal(scores.setdefault("direct", native), native)
            scores[scene] = u
            orig = array(cross/(scene+"_"+key+".npz"))
            np.testing.assert_array_equal(orig["index"], ids)
            np.testing.assert_array_equal(orig["h"], order)
            np.testing.assert_allclose(orig["u"], u, atol=1e-12, rtol=0)
            if scene == "frame":
                for k in ("H", "BBh"):
                    x = control[scene][key][1][k]
                    np.testing.assert_array_equal(x, orig[k])
                    require((x == x[:, :1]).all(), "historic versions")
                    scores[k] = x[:, 0]
        np.savez(out/(key+"_bank.npz"), **scores)
        for m in MODES:
            np.savez(out/(key+"_"+m+".npz"), **first(sha, scores["frame"], common["h"], m))
    h, g = common["h"], common["g"]
    require(np.isin(h, (-1, 0, 1)).all() and np.isin(g, (-1, 0, 1)).all() and
            sum(h != 0) == 251 and sum(g != 0) == 167 and sum(h*g != 0) == 131 and
            sum(changed) == 130 and not np.any(changed & (h*g == 0)), "coverage")
    print("dual", sum(h != 0), "changed", sum(changed), "order conflict", sum(changed & (h != g)))
    np.savez(out/"common.npz", **common)
    seal(out, __file__, previous=PINS["lower"], cross=CROSS)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("base", "archive", "fit", "first_run", "second", "cap", "resp", "cross", "root"):
        cli.add_argument(k, type=Path)
    run(**vars(cli.parse_args()))
