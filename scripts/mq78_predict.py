"""Reconstruct and seal the automatic training-panel policies before scoring.

python -B scripts/mq78_predict.py MQ57 MQ58 D4 D8 M4 M8 BASE MQ8 MQ37 MQ39 MQ43 MQ65 MQ69 NEW
D4/D8 and M4/M8 are the original MQ57 and MQ58 raw capture folders.
"""
import argparse
from pathlib import Path

import numpy as np
from mq8_data import digest, dump, read
from mq30_data import plan, components
from mq33_inputs import image
from mq43_views import hands, hand_binding
from mq43_decide import observations
from mq49_cross import PINS
from mq57_capture import inputs as supplied
from mq58_capture import inputs as automatic, JOBS
from mq61_score import array
from mq65_data import different
from mq69_data import LOWER
from mq77_inputs import MODELS, load, seal, MAP, SEALS, VIEWS, capture
from mq77_policy import order, require
import mq78_agent

PROTOCOL = Path(__file__).resolve().parents[1]/"reports/mq78_shift/protocol.md"
MQ69 = "af319db0bb3b7c16bf870a5e9a97bde1429a97ac0eb8c60bc7b2113877090b67"
CHECK = ("model", "revision", "seed", "ids", "pixels", "dtype", "attention", "torch",
         "transformers", "python", "cuda")


def stamps(records, folder, renderer, ranges):
    data = read(folder/"scores.jsonl")
    rendered = []
    for r, row in zip(records, data, strict=True):
        _, stamp = renderer(r)
        require(stamp == row["stamp"], "rendered inputs")
        rendered.append(stamp[ranges])
    return rendered


def hico(old, mid, captures, out):
    views = load(old/"blind/views.json", VIEWS[0])
    geo = mid/"geometry"
    jobs, refs = load(geo/"jobs.json", JOBS), load(geo/"map.json", MAP[0])
    require(len(views) == len(refs) == len({v["sha"] for v in views}) == 112, "HICO panel")
    sources = [load(root/"score/seal.json", pin)["source"]
               for root, pin in zip((old, mid), SEALS[:2])]
    idx, side = np.full((2, 112), -1), np.zeros((2, 112), dtype=int)
    for i, (v, mapping) in enumerate(zip(views, refs, strict=True)):
        require(i == mapping["i"], "row")
        for t, name in enumerate(("R", "F")):
            ref = mapping["refs"][name]
            if ref is None:
                continue
            j, left = ref
            r = jobs[j]
            require(r["i"] == i and all(v[k] == r[k] for k in
                    ("sha", "size", "name", "person", "image")) and left in (0, 1)
                    and r["points"][0][0] < r["points"][1][0], "photo or geometry")
            idx[t, i], side[t, i] = j, 1-2*left
    versions = {}
    for m, key in enumerate(MODELS):
        first, second = captures[m], captures[2+m]
        d, t, rev = capture(first, sources[0][key], key, old/"blind/seal.json", 112)
        z, u, version = capture(second, sources[1][key], key, geo/"jobs.json", len(jobs))
        c, e = [load(r/"config.json") for r in (first, second)]
        require(rev == version and all(c[k] == e[k] for k in CHECK)
                and c["arms"] == ["direct", "identity", "action", "boxed"]
                and e["arms"] == ["action"], "capture configuration")
        versions[key] = {k: c[k] for k in CHECK if k != "model"}
        original = stamps(views, first, supplied, slice(4, 6))
        variants = stamps(jobs, second, automatic, slice(None))
        for j, row in enumerate(jobs):
            i = row["i"]
            require([x[1] for x in variants[j]] == [x[1] for x in original[i]]
                    and np.array_equal(t[i, 4:6], u[j]), "question or length")
        different_pixels = np.array([a >= 0 and b >= 0 and all(
            p[0] != q[0] for p, q in zip(variants[a], variants[b])) for a, b in idx.T])
        av = np.where((idx >= 0)[:, :, None], order(z)[idx.clip(min=0)], 0.)
        pred = mq78_agent.decide(*av, *side, different_pixels, order(d[:, :2], True), np.zeros(112))
        np.savez(out/(key+"_old.npz"), **pred, index=idx)
    return versions


def mirror(base, archive, prior, cap, resp, lower, agent, out):
    data, low = agent/"data", lower/"data"
    seal(data, MQ69)
    seal(low, LOWER)
    source = load(resp/"blind/seal.json", PINS["hand"])["inputs"]
    require(digest(cap/"seal.json") == source["capture"], "hand archive")
    mode, jobs, orders = hands(base, archive, prior, cap)
    common, meta = array(low/"common.npz"), array(data/"meta.npz")
    ids = np.r_[[x[0] for x in jobs], common["ids"]]
    public, index, _, parts = plan(base)
    require(mode == "full" and len(jobs) == 240 and len(set(ids)) == 609, "target counts")
    for value, truth in [(ids, meta["ids"]), (parts[ids], meta["part"]),
                         (components(public, index)[ids], meta["group"])]:
        np.testing.assert_array_equal(value, truth)
    delta = []
    for _, im, req, slots in jobs:
        f, q = slots["original"], slots["track"]
        delta.append(False if f is None or q is None or f == q else
                     different(image(im), req, {"frame": f, "question": q}))
    changed = np.r_[delta, common["changed"]].astype(bool)
    for key in MODELS:
        raw, sha = observations("hand", mode, jobs, orders, hand_binding(key, archive, cap, mode),
                                resp/key)
        require(sha == source[key], "candidate response pin")
        bank = array(low/(key+"_bank.npz"))
        d = array(data/(key+"_mirror.npz"))
        direct, a, h = raw["original"]
        _, b, g = raw["track"]
        for new, old in ((np.r_[a, bank["frame"]], d["screen"]),
                         (np.r_[h, common["h"]], d["h"]),
                         (np.r_[direct, bank["direct"]], d["direct"])):
            np.testing.assert_allclose(new, old, rtol=0., atol=1e-10)
        pred = mq78_agent.decide(d["screen"], np.r_[b, bank["question"]], d["h"],
                                np.r_[g, common["g"]], changed, d["direct"], d["single"])
        np.savez(out/(key+"_mirror.npz"), **pred, ids=ids)


def signature():
    return dict(protocol=digest(PROTOCOL), agent=digest(Path(mq78_agent.__file__)),
                predictor=digest(Path(__file__)))


def run(old, mid, captures, base, archive, prior, cap, resp, lower, agent, out):
    out.mkdir()
    before = signature()
    config = hico(old, mid, captures, out)
    mirror(base, archive, prior, cap, resp, lower, agent, out)
    require(before == signature(), "changed versions")
    for group in ("old", "mirror"):
        d, e = [array(out/(k+"_"+group+".npz")) for k in MODELS]
        for f in ("h", "g", "single", "changed", "calls"):
            np.testing.assert_array_equal(d[f], e[f])
        print(group, "rows, original, changed, single, cost", len(d["h"]), np.count_nonzero(d["h"]),
              d["changed"].sum(), np.count_nonzero(d["single"]), d["calls"].sum())
    dump(out/"seal.json", dict(**before, config=config,
         files={p.name: digest(p) for p in out.glob("*.npz")}))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ("old", "mid", "captures", "base", "archive", "prior", "cap", "resp",
                  "lower", "agent", "out"):
        cli.add_argument(field, type=Path, nargs=4 if field == "captures" else None)
    run(**vars(cli.parse_args()))
