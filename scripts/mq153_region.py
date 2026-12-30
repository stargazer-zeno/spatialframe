"""MQ153. Hold all saved actions fixed while changing the VISOR return region.

python -B scripts/mq153_region.py RUNS INPUTS CONTROLS PILOT NEW_JSON
Read sealed training archives and compare identity, localization and joint hits.
"""
import argparse
from pathlib import Path

import numpy as np

from mq8_data import digest, dump
from mq77_inputs import load
from mq77_policy import require
from mq107_score import match, convert
import mq151_data as data
import mq151_stats as stats
import mq152_inputs as inputs
import mq152_score as score

REPORTS = Path(__file__).resolve().parents[1]/"reports"
ARCHIVE = "4925cbd3f2c9ce2bc2757422e1c64160090131c1834f9f2e2da67d7ae5df3a91"
RECENT = "14b4deaf2350dd89bf274d6400bf11933434f69a6b92c736a81059a158e0547f"


def read_actions(root, inp, linear, pilot):
    recent = load(REPORTS/"mq152_set/results.json", RECENT)
    prior = inputs.previous(root)
    rows = load(prior/"inputs/inputs.json")["visor"]
    old = load(prior/"fit/answers.json")["visor"]
    pin = recent["pilot"]["config"]["inputs"]
    z = inputs.checked(inp, pin)
    pred, _ = score.predictions(z, pin, linear, recent["controls"], pilot, recent["gpu"])
    actions = score.actions(z["visor"], pred["visor"], rows, old)
    for name in old[0]:
        choices = [r[name] for r in old]
        require(actions.setdefault(name, choices) == choices, "decision changed")
    require(len(rows) == 764 and sum(r["fee"] for r in rows) == 320, "frozen inputs")
    return rows, actions


def mapping(boxes, hands, target):
    slots, direction = match(boxes, hands)
    require(target in (-1, 1), "contact label")
    valid = [s for s in (-1, 1) if convert({"s": s}, slots)["s"] == target]
    strict = direction != 0 and sorted(slots) == [-1, 1]
    return valid, strict


def references(root, rows):
    original, pairs = data.visor_truth(root, rows)
    local = [r.copy() for r in original]
    links = load(data.run(root, "106_masks")/"visor/join.json")
    table = load(data.run(root, "88_binding")/"data/rows.json", data.REGISTRY)
    strict = {k: np.zeros(len(original), bool) for k in ("combined", "local")}
    for i, (row, src) in enumerate(zip(rows, links, strict=True)):
        gold = table[src["i"]]["gold"][src["j"]]
        a, strict["combined"][i] = mapping(row["region"], src["hands"], gold)
        require(a == original[i]["valid"], "original identity")
        local[i]["valid"], strict["local"][i] = mapping(row["hands"], src["hands"], gold)
        require(original[i]["overlap"] == local[i]["overlap"], "object changed")
    return dict(combined=original, local=local), strict, np.array(pairs)


def rate(delta, groups):
    """Cluster resampling also for paired differences in differences."""
    d = np.asarray(delta, int)
    require(d.shape == np.asarray(groups).shape and len(d) > 0, "groups")
    keys, inverse = np.unique(groups, return_inverse=True)
    ids = inverse.ravel()
    counts = np.bincount(ids)
    totals = np.bincount(ids, weights=d)
    sample = np.random.default_rng(stats.SEED).integers(len(keys), size=(10000, len(keys)))
    pp = 100*totals[sample].sum(1)/counts[sample].sum(1)
    return dict(net=int(d.sum()), pp=round(float(100*d.mean()), 4),
                ci=np.round(np.percentile(pp, [2.5, 97.5]), 4).tolist(),
                up=int(sum(totals > 0)), down=int(sum(totals < 0)))


def summary(acc, ok, groups, pairs):
    require(len(ok) == len(groups), "mask")
    a, b = pairs.T
    require(np.all(groups[a] == groups[b]) and sorted(np.r_[a, b]) == list(range(len(ok))), "partition")
    both = ok[a] & ok[b]
    results = {}
    baseline = acc["A"][ok, 2]
    for k, h in acc.items():
        scores = h[ok, 2]
        results[k] = dict(hits=h[ok].sum(0).tolist(), gain=int(sum(scores & ~baseline)),
                          harm=int(sum(~scores & baseline)), paired=int(sum(both & h[a, 2] & h[b, 2])))
    return dict(n=int(ok.sum()), participants=len(set(groups[ok])), pairs=int(both.sum()),
                counts=results)


def difference(acc, pairs, g, arm):
    a, b = pairs.T
    aggr = {}
    changes = {}
    for name, h in acc.items():
        aggr[name] = {}
        joint = h[arm][:, 2]
        base = h["A"][:, 2]
        changes[name] = dict(single=joint.astype(int)-base.astype(int),
                             paired=(joint[a] & joint[b]).astype(int)-(base[a] & base[b]).astype(int))
        for k, delta in changes[name].items():
            aggr[name][k] = rate(delta, g if k == "single" else g[a])
    aggr["local_minus_combined"] = {
        k: rate(changes["local"][k]-changes["combined"][k], g if k == "single" else g[a])
        for k in ("single", "paired")}
    return aggr


def check_history(section):
    saved = load(REPORTS/"mq151_binding/results.json", ARCHIVE)["visor"]
    recent = load(REPORTS/"mq152_set/results.json", RECENT)["visor"]["PT"]
    expected = {k: v["hits"] for k, v in saved["arms"].items()}
    require(set(section["counts"]) == set(expected) | set(recent["counts"]), "missing arm")
    for table, pairs in ((expected, saved["paired"]["hits"]), (recent["counts"], recent["paired"]["counts"])):
        for k, counts in table.items():
            row = section["counts"][k]
            require(row["hits"] == counts and row["paired"] == pairs[k], "prior score "+k)


def main(root, inp, linear, pilot, out):
    require(not out.exists(), "fresh output")
    rows, frozen = read_actions(root, inp, linear, pilot)
    truth, strict, pairs = references(root, rows)
    groups = np.array([r["group"] for r in truth["combined"]])
    require(len(groups) == 794 and len(set(groups)) == 23 and len(pairs) == 397, "population")
    acc = {name: score.evaluate(rows, refs, frozen, 0) for name, refs in truth.items()}
    overlap = strict["combined"] & strict["local"]
    result = dict(plan=digest(REPORTS/"mq153_native/protocol.md"), seed=stats.SEED,
                  archive=ARCHIVE, recent=RECENT, requests=sum(x["fee"] for x in rows))
    for name, raw in acc.items():
        result[name] = dict(full=summary(raw, np.ones(len(groups), bool), groups, pairs),
                            strict=summary(raw, strict[name], groups, pairs),
                            common=summary(raw, overlap, groups, pairs))
    check_history(result["combined"]["full"])
    changed = {}
    for arm, h in acc["combined"].items():
        same = acc["local"][arm]
        require(np.array_equal(h[:, 0], same[:, 0]), "object invariance")
        changed[arm] = dict(gain=int(sum(same[:, 2] & ~h[:, 2])), harm=int(sum(h[:, 2] & ~same[:, 2])))
    result["change"] = changed
    result["contrasts"] = {arm: difference(acc, pairs, groups, arm) for arm in ("J", "relative")}
    print("strict counts", {k: int(v.sum()) for k, v in strict.items()}, int(overlap.sum()))
    for name in acc:
        for s in ("full", "strict", "common"):
            z = result[name][s]
            print(name, s, z["n"], z["pairs"], {k: z["counts"][k]["hits"][2] for k in ("A", "J", "relative")})
    print(result["contrasts"]["J"])
    dump(out, result)
    print(digest(out))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("root", "inp", "linear", "pilot", "out"):
        parser.add_argument(field, type=Path)
    main(**vars(parser.parse_args()))
