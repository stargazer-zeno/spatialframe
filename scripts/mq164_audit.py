"""Audit sealed MQ164 actions, donor substitutions and paired results after scoring.

python -B scripts/mq164_audit.py RUNS BLIND PIN SUMMARY NEW_JSON
Use earlier training archives and counts, and report extra MQ84 comparisons.
"""
import argparse
from pathlib import Path
import numpy as np

from mq8_data import digest, dump, DATA, read
from mq61_score import array
from mq77_inputs import load, seal, MODELS
from mq77_policy import require
from mq83_score import targets, BLIND
from mq90_inputs import TIMING
from mq90_auto import LABELS
from mq150_data import same, run, LOCKED, HICO
from mq163_audit import box_hit
from mq164_lock import frozen, PANELS
from mq164_policy import DRAWS
from mq164_inputs import TILES, FULL


def criterion(ab, ba, aa, bb):
    """Both duplicate scores must be strictly inside the two mixed scores."""
    lo, hi = np.minimum(ab, ba), np.maximum(ab, ba)
    return np.minimum(np.minimum(aa, bb)-lo, hi-np.maximum(aa, bb))


def donors(z, votes, bank, arm):
    """Recompute all randomized rankings using interval containment."""
    ab, ba = z["color"].mean(2).T
    ba = -ba
    aa, bb = z["repeat"].mean(2).T
    ix = z["ix"]
    pool = votes["crop"][ix] != votes["base"][ix]
    main = votes["replace"][ix] != votes["base"][ix]
    same((criterion(ab, ba, aa, bb) > 1e-12) & pool, main)
    bins = z["bins"] if arm == "matched" else np.zeros(len(ix))
    allow = bins[:, None] == bins[None, :]
    move = allow.sum(1) > 1
    same(move, bank["mobile"])
    i = np.arange(len(ix))
    allow[i, i] = ~move
    if arm == "shuffle_gap":
        half = (aa-bb)/2
        center = (aa+bb)[:, None]/2
        a, b = center+half, center-half
    else:
        a, b = aa, bb
    margin = criterion(ab[:, None], ba[:, None], a, b)
    accept = (margin > 1e-12) & pool[:, None]
    np.testing.assert_allclose(bank["chance"], (accept & allow).sum(1)/allow.sum(1), atol=1e-12)
    fixed, idx = bank["rotate"], bank["donor"]
    require(idx.shape == (DRAWS, len(ix)) and allow[i, fixed].all() and allow[i, idx].all()
            and np.all(np.sort(idx, axis=1) == i), "donor conditions")
    same(accept[i, fixed], votes[arm][ix] != votes["base"][ix])
    same(accept[i, idx], bank["threshold"])
    changeable = np.flatnonzero(move & pool)
    q = int(sum(main[changeable]))
    expected = np.tile(main, (DRAWS, 1))
    for j, perm in enumerate(idx):
        expected[j, changeable] = False
        ranked = sorted(changeable, key=lambda pos: -margin[pos, perm[pos]])
        expected[j, ranked[:q]] = True
    same(expected, bank["quota"])


def compare(h, baseline):
    return dict(correct=int(sum(h)), fixed=int(sum(h & ~baseline)), harmed=int(sum(~h & baseline)))


def audit(root, folder, pin, summary, out):
    frozen(folder, pin)
    report = load(summary)
    require(report["pin"] == pin, "summary")
    source = run(root, "16_body")
    early = run(root, "83_mapping")/"blind"
    seal(early, BLIND)
    y = targets(source, run(root, "58_cross"), run(root, "60_transfer"), run(root, "61_route"), early)
    old = run(root, "161_evidence")/"blind"
    seal(old, FULL)
    full = array(old/"observations.npz")
    gold = {r["id"]: r["answer"] for r in read(DATA/"train_gold.jsonl")}
    index = read(source/"plan/index.jsonl")
    y["full"] = np.array([1 if gold[index[i]["id"]] == "B" else -1 for i in full["ids"]])
    timed, tiles = [run(root, name)/"blind" for name in ("84_timing", "86_tiles")]
    seal(timed, TIMING)
    seal(tiles, TILES)
    prior = run(root, "90_grounding")
    seal(prior/"locked", LOCKED)
    base = run(root, "128_hico")
    seal(base/"selected", seal(base/"blind", HICO)["selected"])
    labels = load(prior/"corrected/labels.json", LABELS)
    data = list(zip(load(prior/"locked/evidence.json"), load(base/"selected/routes.json"),
                    labels, strict=True))[112:354]
    same([v["y"] for _, _, v in data], y["transfer"])
    obj = np.array([box_hit(r["boxes"]["P"], v["obj"]) for v, r, _ in data])
    n = 0
    extra = {}
    for tag in PANELS:
        shared = {}
        name = "mirror" if tag == "full" else tag
        for j, m in enumerate(MODELS):
            f = tag+"_"+m
            z = array(folder/(f+".npz"))
            v = array(folder/(f+"_votes.npz"))
            hist = array(tiles/(name+"_"+m+".npz"))
            legacy = array(timed/(name+"_"+m+".npz"))
            ix = z["ix"]
            if tag == "full":
                same(z["ids"], full["ids"])
                same(v["base"], full["base"][:, j])
                hand = np.sort(array(run(root, "61_route")/"input/target.npz")["ids"][hist["rows"]])
                keep = (full["part"] == "hand") & (full["kind"] == "original")
                same(np.sort(ix), np.flatnonzero(keep))
                same(len(set(full["ids"][ix]) & set(hand)), 172)
            else:
                same(v["base"], legacy["L"])
                same(v["crop"], hist["C"])
                same(z["color"], hist["C_raw"])
                same(z["repeat"], hist["D_raw"])
            raw = z["color"]
            same(v["crop"][ix], np.sign(raw.sum((1, 2)))*z["h"])
            same(v["stable"][ix], np.where((raw.mean(2).prod(1) > 0),
                                            v["crop"][ix], v["base"][ix]))
            for arm in ("rotate", "matched", "shuffle_gap"):
                donors(z, v, array(folder/(f+"_"+arm+".npz")), arm)
            for metric, valid in (("side", np.ones(len(y[tag]), bool)), ("joint", obj)):
                if metric == "joint" and tag != "transfer":
                    continue
                r = report["panels"][tag][m][metric]
                hits = {k: (b == y[tag]) & valid for k, b in v.items()}
                for k, h in hits.items():
                    rec = r["policies"][k]
                    same(int(sum(h)), rec["correct"])
                    for key, now, before in (("vs_base", h, hits["base"]),
                                              ("replace_minus", hits["replace"], h)):
                        c = compare(now, before)
                        same([c[t] for t in ("fixed", "harmed")],
                             [rec[key][t] for t in ("fixed", "harmed")])
                    n += 1
                    flags = shared.setdefault(metric, {})
                    flags[k] = ~h if k not in flags else flags[k] & ~h
                if tag != "full":
                    extra[f+"_"+metric] = {k: compare((legacy[k] == y[tag]) & valid, hits["replace"])
                                          for k in ("E", "X", "N", "L")}
            print(tag, m, "all donor actions and scores verified")
        for metric, flags in shared.items():
            for k, miss in flags.items():
                same(sum(miss), report["panels"][tag]["common_wrong"][metric][k])
    require(n == 148, "unexpected comparison count")
    dump(out, dict(counts=n, streams=18, draws_per_stream=DRAWS, post_score=extra,
                   summary=digest(summary), pin=pin, code=digest(Path(__file__))))
    print("verified", n, "counts and 18 donor streams")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "folder", "pin", "summary", "out"):
        cli.add_argument(name, type=str if name == "pin" else Path)
    audit(**vars(cli.parse_args()))
