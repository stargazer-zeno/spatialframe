"""Check HICO/MirrorQA separation and recover anonymous ring features.

Run mq61_data.py MQ57 MQ58 MQ60 Q4A Q8A Q4B Q8B BASE ARCHIVE FIT PRIOR
CAPTURE RESP NEW. Q arguments point to the sealed model output directories.
No MirrorQA answers are read. Historical baselines stay separate.
"""
import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path

import numpy as np
from mq8_data import digest, dump, checked
from mq16_fit import load, require
from mq23_transfer import verify
from mq30_data import components, plan
from mq33_inputs import image
from mq37_source import state_of
from mq39_inputs import rows
from mq43_views import hands
from mq46_switch import inputs, prepare
from mq49_cross import PINS
from mq50_loss import contrast
from mq57_panel import mirror
from mq57_prepare import photo
from mq57_capture import SUFFIX
from mq58_capture import replay as replay58
from mq58_score import bind as bind58, match, OLD
from mq59_score import PRIOR
from mq60_capture import replay as replay60
from mq60_score import bind as bind60, SEAL

KEYS = ("q4", "q8")
PROTOCOL = Path(__file__).resolve().parents[1]/"reports/mq61_route/protocol.md"
SCORE = "392f362becad2c4ee1e0416b1acb2281d91c109ecbb5a2a5836277af78848a1c"


def pixels(im):
    return im.size, sha256(im.tobytes()).digest()


def overlap(old, new, cohort):
    photos = load(old/"blind/views.json") + load(new/"blind/views.json")
    src = {r["sha"] for r in photos}
    dst = {r["sha"] for _, r, *_ in cohort}
    require(len(src) == 354 and len(dst) == 240 and src.isdisjoint(dst), "file overlap")
    a = {pixels(photo(r)) for r in photos}
    b = {pixels(image(r)) for _, r, *_ in cohort}
    require(len(a) == len(src) and a.isdisjoint(b), "RGB overlap")
    upstream = {r["sha256"]: r["upstream_source"] for r in mirror()}
    require(dst <= upstream.keys(), "source coverage")
    return dict(source=len(src), target=len(dst), target_rgb=len(b), shared_files=0, shared_rgb=0,
                unknown=sum(upstream[d] == "unknown" for d in dst),
                hico_named=sum("hico" in upstream[d].lower() for d in dst))


def sealed(root, pin):
    verify(root, {"seal.json": pin})
    s = load(root/"seal.json")
    verify(root, s["files"])
    return s


def source(old, mid, new, sets, archive):
    sealed(old/"score", OLD)
    s1 = sealed(mid/"score", PRIOR)
    s2 = sealed(new/"score", SCORE)
    sealed(new/"panel", SEAL)
    j1, refs1, im1 = bind58(old, mid/"geometry")
    im2, j2, refs2 = bind60(new)
    records = []
    for block, (images, jobs, root, geom, run, method, pins) in enumerate((
            (im1, j1, old, mid/"geometry", sets[0], replay58, s1["source"]),
            (im2, j2, new, new/"pose", sets[1], replay60, s2["captures"]))):
        z = {}
        for k, folder in zip(KEYS, run, strict=True):
            require(digest(folder/"seal.json") == pins[k], "score binding")
            z[k] = method(folder, geom/"jobs.json", archive, k)
        joints = load(root/"pose/joints.json")
        truth = load(new/"panel/truth.json" if block else old/"score/q4.json")
        for i, (g, p, im) in enumerate(zip(truth, joints, images, strict=True)):
            if not block:
                ref = refs1[i]["refs"]["R"]
                require(g["noun"] == im["name"] and g["i"] == i, "old order")
                pts = [im["points"][g["left"]], im["points"][1-g["left"]]]
            else:
                require(g["sha"] == im["sha"], "new order")
                ref = refs2[i]["action"] if refs2[i]["count"] == 2 and g["wrist"] == "both" else None
                pts = g["points"]
            if not ref:
                continue
            j, left = ref
            job = jobs[j]
            w = p["joints"][9:11]
            require(job["sha"] == im["sha"] == p["sha"] and job["i"] == p["i"] == i
                    and job["points"] == sorted(v[:2] for v in w) and
                    int(w[0][0] > w[1][0]) == left and min(t[2] for t in w) >= .5, "wrist binding")
            assign, located = match(job["points"], pts)
            if assign == -1:
                continue
            records.append(dict(block=block, row=i, job=j, sha=im["sha"], noun=im["name"],
                y=2*g["side"]-1, h=1-2*left, ref=1-2*assign, located=located,
                conf=w[1][2]-w[0][2], **{k: z[k][j] for k in KEYS}))
    require(len({r["sha"] for r in records}) == len(records), "training duplicates")
    return {k: np.asarray([r[k] for r in records]) for k in records[0]}


def quality(joints, size, hand):
    def valid(p):
        x, y, s = p
        return s >= .5 and 0 <= x < size[0] and 0 <= y < size[1]
    start = 91 + 21*hand
    conf = [p[2] for p in joints[start:start+21] if valid(p)]
    if len(conf) >= 5:
        return float(np.mean(conf))
    p = joints[9+hand]
    return p[2] if valid(p) else 0.


def recover(jobs, folder):
    raw = checked(folder, "logits.jsonl", "seal.json")
    act, opt = np.zeros((len(jobs), 2, 10)), []
    start = 0
    for j, (i, _, specs, slots) in enumerate(jobs):
        block = raw[start:start+len(specs)]
        start += len(specs)
        require(all(t["i"] == i for t in block) and
                [t["view"] for t in block] == [s[0] for s in specs], "job order")
        scores = {t["view"]: t["scores"] for t in block}
        opt.append([scores["choice"+str(c)] for c in (0, 1)])
        slot = slots["original"]
        if slot is not None:
            require(all(t.endswith(SUFFIX) for name, t, _, _ in specs if name.startswith("act")), "prompt")
            act[j] = [scores[f"act{slot}_{c}"] for c in (0, 1)]
    require(start == len(raw), "response count")
    return act, np.asarray(opt, float)


def target(base, archive, fit, prior, cap, resp, cohort):
    public, idx, folds, parts = plan(base)
    blind = resp/"blind"
    require(digest(blind/"seal.json") == PINS["hand"], "MQ48")
    kind, raw = inputs(blind, base, archive, public, idx, [cap, resp/"q4", resp/"q8"], None, prior)
    require(kind == "hand", "population")
    jobs = hands(base, archive, prior, cap)[1]
    frozen = prepare(fit, blind, archive, public, idx, folds, parts, kind, raw)["original"]
    ids = np.array([i for i, *_ in cohort])
    state = np.array([state_of(p, im["size"]) for _, im, p, _ in cohort])
    conf = np.array([quality(p, im["size"], 1)-quality(p, im["size"], 0) for _, im, p, _ in cohort])
    data = dict(ids=ids, cluster=components(public, idx)[ids], state=state, conf=conf)
    history = {}
    for k in KEYS:
        order, d, f = frozen[k]
        require(np.array_equal(order, ids) and np.array_equal(f["h"] != 0, state == 3)
                and np.array_equal(data.setdefault("h", f["h"]), f["h"]), "target order")
        z, choices = recover(jobs, resp/k)
        opt = choices[:, :, 1]-choices[:, :, 0]
        direct = (opt[:, 0]-opt[:, 1])/2
        np.testing.assert_allclose(direct, raw[1][k]["original"][0].mean(1), atol=1e-10, rtol=0)
        np.testing.assert_allclose(contrast(z)[:, -1], f["u"].mean(1), atol=1e-10, rtol=0)
        data[k], data[k+"_choice"] = z, choices
        for name in ("H", "BBh", "M"):
            history[k+"_"+name] = d[name]
    return data, history


def run(old, mid, new, a4, a8, b4, b8, base, archive, fit, prior, cap, resp, out):
    cohort = rows(base, archive, prior, "full")
    audit = overlap(old, new, cohort)
    print("overlap", audit, flush=True)
    train = source(old, mid, new, ((a4, a8), (b4, b8)), archive)
    test, history = target(base, archive, fit, prior, cap, resp, cohort)
    audit.update(n=len(train["y"]), nouns=len(set(train["noun"])), located=int(train["located"].sum()),
        source_panels=np.bincount(train["block"]).tolist(), identity=int(sum(train["ref"] == train["h"])),
        grid=[[int(sum((train["ref"] == h) & (train["y"] == y))) for y in (-1, 1)] for h in (-1, 1)],
        clusters=len(set(test["cluster"])), states={str(k): int(v) for k, v in Counter(test["state"]).items()})
    out.mkdir()
    for name, data in (("train", train), ("target", test), ("history", history)):
        np.savez(out/(name+".npz"), **data)
    dump(out/"audit.json", audit)
    dump(out/"seal.json", dict(code=digest(Path(__file__)), protocol=digest(PROTOCOL),
        files={p.name: digest(p) for p in out.iterdir()}))
    print(audit)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("old", "mid", "new", "a4", "a8", "b4", "b8", "base", "archive",
              "fit", "prior", "cap", "resp", "out"):
        cli.add_argument(k, type=Path)
    run(**vars(cli.parse_args()))
