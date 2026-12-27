"""Evaluate sealed automatic box votes against fixed training answers and targets.

python -B scripts/mq90_auto.py LOCKED SCORE REPLAY PIN OUT_JSON
Only aggregate results leave the run. Cross-verify votes with independent code.
"""
from pathlib import Path
import argparse
from collections import Counter

import numpy as np

from mq8_data import dump, digest
from mq23_join import iou
from mq77_inputs import load, seal, MODELS
from mq77_policy import require
from mq90_check import geometry
from mq90_score import paired, SIZES, LOCKED

LABELS = "ecbcecfa2f7a86e0d21a3914ad864e012f780dd99c820c9b850a91bda1202537"


def opportunity(votes, best, base, y):
    return dict(rescue=(base != y and y in votes),
                rerank=(best == -y and y in votes))


def verify(v, r, z):
    require(r["sha"] == z["sha"] == v["sha"] and r["state"] == z["state"], "identity")
    boxes = z["boxes"]
    use = z["state"] == 3 and bool(boxes)
    require(len(z["votes"]) == (len(boxes) if use else 0), "selection route")
    if boxes:
        pool = dict(v, pool=sorted(boxes))
        estimates = [geometry(dict(pool, obj=b)) for b in boxes]
        votes = [x["T"] for x in estimates] if use else []
        p, u = estimates[0]["P"], estimates[0]["U"]
        s = votes[0] if use and z["top"] == 0 else 0
        require(votes == z["votes"] and [s, p, u] == [z[k] for k in "SPU"], "independent vote")
    else:
        require(not any(z[k] for k in "SPU") and z["top"] is None, "no detection")
    matched = [v["obj"] is not None and iou(v["obj"], b) >= .5 for b in boxes]
    return dict(coverage=any(matched), best=bool(z["top"] == 0 and matched[0]),
                tied=bool(boxes and z["top"] is None), miss=not boxes, multiple=len(boxes) > 1,
                split={-1, 1} <= set(z["votes"]), pair=r["state"] == 3)


def summarize(part):
    names = [r["name"] for r, *_ in part]
    y = np.array([t["y"] for r, t, z, m in part])
    counts = Counter()
    for _, _, _, flags in part:
        counts.update({k: int(v) for k, v in flags.items()})
        counts.update({"pair_"+k: int(v and flags["pair"]) for k, v in flags.items() if k != "pair"})
    models = {}
    for key in MODELS:
        d = {k: np.array([z[k] or r[key]["L"] for r, _, z, _ in part]) for k in "SPU"}
        full, upper = {}, {}
        for old in ("LNE" if all("N" in r[key] for r, *_ in part) else "L"):
            baseline = np.array([r[key][old] for r, *_ in part])
            for k, v in d.items():
                full[k+old] = paired(v, baseline, y, names)
        potential = [opportunity(z["votes"], z["S"], r[key]["L"], t["y"]) for r, t, z, _ in part]
        for field in ("rescue", "rerank"):
            mask = [x[field] for x in potential]
            upper[field] = dict(n=sum(mask), groups=len(set(np.asarray(names)[mask])))
        models[key] = dict(full=full, upper=upper)
    return dict(n=len(part), boxes=sum(len(z["boxes"]) for _, _, z, _ in part),
                applied={k: sum(bool(z[k]) for _, _, z, _ in part) for k in "SPU"},
                flags=dict(counts), models=models)


def screen(panels):
    a, b = (panels[k]["models"] for k in ("transfer", "crossed"))
    def passes(m, k):
        d = a[m]["full"][k+"L"]
        return d["net"] >= 8 and d["min_delete_net"] > 0 and b[m]["full"][k+"L"]["net"] >= 0
    policies = {k: all(passes(m, k) for m in MODELS) for k in "SPU"}
    second = [a[m]["upper"]["rerank"] for m in MODELS]
    train = all(d["n"] >= 8 and d["groups"] >= 4 for d in second)
    return dict(rules=policies, reranking_room=train, stop_local=not (any(policies.values()) or train))


def run(locked, score, replay, pin, out):
    meta = seal(replay, pin)
    seal(locked, LOCKED)
    rows = load(locked/"decisions.json")
    evidence = load(locked/"evidence.json")
    truth = load(score/"labels.json", LABELS)
    current = load(replay/"decisions.json")
    records = [(r, t, z, verify(v, r, z)) for r, t, z, v in
               zip(rows, truth, current, evidence, strict=True)]
    panels = {}
    for panel in [*SIZES, "all"]:
        x = summarize([s for s in records if panel in ("all", s[0]["panel"])])
        panels[panel] = x
        print(panel, x["flags"], x["applied"])
        for k, m in x["models"].items():
            print(k, [(u, t["candidate"], t["gain"], t["harm"]) for u, t in m["full"].items()
                      if u.endswith("L")], m["upper"])
    gates = screen(panels)
    dump(out, dict(panels=panels, gates=gates, metrics=meta["metrics"], replay=pin,
                   capture=meta["capture"], independent_votes_checked=len(records)))
    print(gates)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for field in "locked score replay pin out".split():
        ap.add_argument(field, type=str if field == "pin" else Path)
    run(*vars(ap.parse_args()).values())
