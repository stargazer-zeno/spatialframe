"""Score the sealed MQ164 training replay with original labels and P boxes.

python -B scripts/mq164_score.py RUNS BLIND PIN NEW_JSON
Aggregate only. Uniform marginal expectations and reranked simulations differ.
"""
import argparse
import json
from pathlib import Path
import numpy as np

from mq8_data import digest
from mq61_score import array
from mq77_inputs import load, seal, MODELS
from mq77_policy import require
from mq83_check import KEYS
from mq128_score import collect, outcome
from mq150_data import run, same, HICO
from mq158_score import Interval, REPS
from mq160_score import labels
from mq163_wrists import reference
from mq164_inputs import TILES
from mq164_lock import frozen, PANELS, REPORT
from mq164_policy import SEED, DRAWS

HIST = "d84cd0469a7a81eef9b9ee8d3590cbbcc2ee8b666c0bec8a467c5cab2995a76c"
REFERENCE = ("base", "crop", "stable", "replace", "P", "position", "magnitude")


def effect(ci, hit, before):
    d = ci.compare(hit, before)
    return dict(fixed=d["fixed"], harmed=d["harmed"], net=d["fixed"]-d["harmed"],
                pp=round(d["delta_pp"], 4), ci=np.round(d["ci_pp"], 4).tolist())


def attribution(hit, ix, banks):
    diff = hit["crop"][ix].astype(int)-hit["base"][ix]
    observed = int(sum(hit["replace"])-sum(hit["base"]))
    result = {}
    for k, b in banks.items():
        def describe(a):
            require(a.shape == (DRAWS, len(ix)) and a.dtype == bool, "simulated actions")
            delta = a.astype(float)@diff
            return dict(mean=float(delta.mean()), sd=float(delta.std()),
                        interval=np.percentile(delta, [2.5, 97.5]).tolist(),
                        at_least=float(np.mean(delta >= observed)))
        chance = b["chance"]
        require(np.all((chance >= 0) & (chance <= 1)), "donor probability")
        mobile = b["mobile"]
        result[k] = dict(expected=float(chance@diff), expected_movable=float(chance[mobile]@diff[mobile]),
                         observed_movable=int(sum((hit["replace"][ix].astype(int)-hit["base"][ix])[mobile])),
                         threshold=describe(b["threshold"]), quota=describe(b["quota"]))
    return result


def metric(votes, y, valid, ci, group, ix, banks):
    hit = {k: (v == y) & valid for k, v in votes.items()}
    base, test, crop = [hit[k] for k in ("base", "replace", "crop")]
    pool = votes["base"] != votes["crop"]
    changed = votes["base"] != votes["replace"]
    require(not (changed & ~pool).any(), "unplanned change")
    delta = crop.astype(int)-base
    quota = int(sum(changed))
    summary = dict(base_only=int(sum(delta == -1)), crop_only=int(sum(delta == 1)),
                   neither=int(sum(pool & ~base & ~crop)), union=int(sum(base | crop)),
                   random_net=quota*float(delta.sum())/max(1, int(sum(pool))),
                   donors=attribution(hit, ix, banks), policies={})
    for k, v in hit.items():
        summary["policies"][k] = dict(correct=int(sum(v)), missing=int(sum(votes[k] == 0)),
                                      vs_base=effect(ci, v, base), replace_minus=effect(ci, test, v))
    blocks = [int(sum((test.astype(int)-base)[group == g])) for g in np.unique(group)]
    summary["groups"] = dict(positive=int(sum(x > 0 for x in blocks)), negative=int(sum(x < 0 for x in blocks)),
                             leave_one=[sum(blocks)-max(blocks), sum(blocks)-min(blocks)])
    return summary, hit


def hico_targets(root, z, votes, m):
    rows = collect(run(root, "128_hico"), HICO, run(root, "90_grounding"))["transfer"]
    same(z["sha"], [r["sha"] for r, *_ in rows])
    same(z["group"], [r["name"] for r, *_ in rows])
    same(votes["P"], [a[m]["P"] for _, a, _, _ in rows])
    y = np.array([t for _, _, _, t in rows])
    obj = np.array([outcome(r["boxes"]["P"], b, a[m]["P"], t)[0][0]
                    for r, a, b, t in rows], bool)
    require(int(sum(obj)) == 184, "P box count")
    hand = np.zeros(len(y), int)
    hand[z["ix"]] = z["h"]
    old = array(run(root, "163_conflict")/"blind/transfer.npz")
    same(old["h"], hand)
    ref, close = reference(root, "transfer", old, y)
    keys = run(root, "82_paths")/"data/keys"
    seal(keys, KEYS)
    prev = array(keys/(m+"_score.npz"))
    for k, val in dict(ref=ref, y=y, noun=z["group"], baseline=votes["base"]).items():
        same(prev[k], val)
    strict = prev["strict"].astype(bool)
    same([sum(ref != 0), sum(close), sum(strict)], [114, 111, 85])
    require(not (strict & ~close).any(), "strict rows")
    matched = ref != 0
    same(hand[matched], ref[matched])
    detail = {}
    for label, mask in dict(matched=matched, close=close, strict=strict).items():
        detail[label] = dict(n=int(sum(mask)), correct={
            key: int(sum((v*hand == y*ref) & mask)) for key, v in votes.items() if key in REFERENCE})
    return y, obj, detail


def check_old(old, tag, m, result):
    if tag == "full":
        same(result["side"]["policies"]["base"]["correct"], {"q4": 483, "q8": 488}[m])
        return
    r = old["panels"][tag][m]
    for key, value in result["side"]["policies"].items():
        original = {"base": "L", "crop": "C"}.get(key, key)
        if original in ("L", "C", "O", "G", "M", "N", "R", "direct"):
            same(value["correct"], r["cells"]["full"]["correct"][original])
            same(value["missing"], r["ties"][original])
    if tag == "transfer":
        same([result["joint"]["policies"][k]["correct"] for k in ("base", "P")],
             {"q4": [150, 150], "q8": [137, 151]}[m])


def score(root, folder, pin, out):
    coverage = frozen(folder, pin)
    old = load(REPORT.parent/"mq86_tiles/results.json", HIST)
    require(old["predictions"] == TILES, "previous votes")
    results = {}
    for panel in PANELS:
        r, common = {}, {}
        for m in MODELS:
            prefix = panel+"_"+m
            z = array(folder/(prefix+".npz"))
            votes = array(folder/(prefix+"_votes.npz"))
            banks = {k: array(folder/(prefix+"_"+k+".npz")) for k in ("rotate", "matched", "shuffle_gap")}
            group, ix = z["group"], z["ix"]
            ci = Interval(group)
            require(set(votes) == set(coverage["panels"][panel][m]["calls"]), "cost")
            metrics = dict(side=np.ones(len(group), bool))
            row = dict(n=len(group), groups=ci.count)
            if panel == "transfer":
                y, metrics["joint"], row["wrist"] = hico_targets(root, z, votes, m)
            else:
                y = labels(run(root, "16_body"), z["ids"])
            if m == MODELS[0]:
                first = (y, group, ix)
            else:
                for v, a in zip((y, group, ix), first, strict=True):
                    same(v, a)
            for name, valid in metrics.items():
                stats, hits = metric(votes, y, valid, ci, group, ix, banks)
                row[name] = stats
                c = common.setdefault(name, {})
                for k, h in hits.items():
                    c[k] = ~h if k not in c else c[k] & ~h
                print(panel, m, name, {k: v["correct"] for k, v in stats["policies"].items()})
            check_old(old, panel, m, row)
            r[m] = row
        r["common_wrong"] = {n: {k: int(sum(a)) for k, a in v.items()} for n, v in common.items()}
        results[panel] = r
    with out.open("x") as f:
        json.dump(dict(pin=pin, historical=HIST, panels=results, scorer=digest(Path(__file__)),
                       seed=SEED, bootstrap=REPS, rotations=DRAWS, evidence_verified=False),
                  f, allow_nan=False, separators=(",", ":"), sort_keys=True)
        f.write("\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "folder", "pin", "out"):
        cli.add_argument(name, type=str if name == "pin" else Path)
    score(**vars(cli.parse_args()))
