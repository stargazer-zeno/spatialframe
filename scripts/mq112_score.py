"""Score sealed HICO translation controls. Randomized methods average correctness.

python -B scripts/mq112_score.py MQ90 MQ110 RUN PIN NEW_JSON
"""
import argparse
from pathlib import Path

import numpy as np

from mq8_data import digest, dump
from mq23_join import iou
from mq77_inputs import load, seal, MODELS
from mq77_policy import require
from mq90_auto import LABELS
from mq90_score import LOCKED, SEED
from mq106_inputs import DINO
from mq111_queue import BLIND
from mq112_inputs import PLAN, ARMS
import mq112_decode as decoder

INDEX = {"source": list(range(112)), "crossed": list(range(354, 422))}
INDEX["both"] = INDEX["source"]+INDEX["crossed"]


def mean_correct(x):
    """Collapse the three preassigned locations within each photo, never pool logits."""
    return {**x, **{s: np.mean([x[s+str(j)] for j in (1, 2, 3)], axis=0) for s in ("R", "M")}}


def group_stats(values, names, scale=1.):
    x = np.asarray(values, float)
    require(x.ndim == 1 and len(x) == len(names) and np.isfinite(x).all(), "values")
    labels, code, n = np.unique(names, return_inverse=True, return_counts=True)
    total = np.bincount(code.reshape(-1), weights=x)
    g = len(labels)
    require(g >= 2, "clusters")
    draws = np.random.default_rng(SEED).integers(g, size=(10000, g))
    avg = scale*total[draws].sum(1)/n[draws].sum(1)
    return dict(n=len(x), groups=g, sum=round(float(x.sum()), 5),
                mean=round(float(scale*x.mean()), 5), macro=round(float(scale*(total/n).mean()), 5),
                low_delete=round(float(x.sum()-total.max()), 5),
                interval=np.percentile(avg, [2.5, 97.5]).round(5).tolist())


def metrics(key, indices, old, truth, hits, data):
    selected = [i for i in indices if i in data and "C" in data[i]["votes"]]
    names = [old[i]["name"] for i in indices]
    nouns = [old[i]["name"] for i in selected]
    hit = np.array([hits[i] for i in indices])
    scores = {}
    for arm in (*ARMS, "L"):
        success = []
        for i in indices:
            earlier = old[i][key]
            if i in data and arm != "L":
                row = data[i]["votes"]
                pred = row.get(arm, row["B"])
                require("N" not in earlier or earlier["N"] == row["B"], "crossed drift")
            else:
                pred = earlier["L"]
                require(arm == "L" or old[i]["state"] != 3, "missing dual input")
            success.append(pred == truth[i])
        scores[arm] = np.array(success, float)
    acc = mean_correct(scores)
    counts = {}
    for method, values in acc.items():
        counts[method] = dict(side=round(float(values.sum()), 4),
                              joint=round(float(values[hit].sum()), 4),
                              gain=round(float((values*(1-acc["B"])).sum()), 4),
                              harm=round(float(((1-values)*acc["B"]).sum()), 4))
    margins = mean_correct({k: np.array([data[i]["margins"][k]*truth[i] for i in selected]) for k in ARMS})
    tests = {}
    for a, b in ("CB", "CR", "CM", "RB", "MB"):
        diff = acc[a]-acc[b]
        tests[a+b] = dict(side=group_stats(diff, names, 100),
                          joint=group_stats(hit*diff, names, 100),
                          margin=group_stats(margins[a]-margins[b], nouns))
    return dict(counts=counts, tests=tests), acc["C"]-acc["B"]


def locations(active):
    stats = {}
    for family in ("C", "R", "M"):
        items = [v for row in active for k, v in row["moves"].items() if k.startswith(family)]
        stats[family] = dict(n=len(items), inside=sum(v["inside"] for v in items),
             **{s: round(float(np.median([v[s] for v in items])), 5) for s in ("drift", "shift", "overlap")})
    return stats


def run(prev, frozen, root, pin, out):
    info = seal(root/"blind", pin)
    require(info["protocol"] == digest(PLAN) and info["code"] == digest(Path(decoder.__file__)), "decoder")
    seal(root/"views", info["inputs"])
    seal(prev/"locked", LOCKED)
    seal(prev/"replay", DINO)
    seal(frozen/"blind", BLIND)
    old = load(prev/"locked/decisions.json")
    evidence = load(prev/"locked/evidence.json")
    det = load(prev/"replay/decisions.json")
    chosen = load(frozen/"blind/choices.json")
    truth = [r["y"] for r in load(prev/"corrected/labels.json", LABELS)]
    hits = {}
    for tag in ("source", "crossed"):
        for j, i in enumerate(INDEX[tag]):
            a = old[i]
            require(a["panel"] == tag and a["i"] == j and a["sha"] ==
                    evidence[i]["sha"] == det[i]["sha"] == chosen[i]["sha"], "old association")
            k = chosen[i]["picks"]["pose"]["P"]
            hits[i] = k is not None and iou(det[i]["boxes"][k], evidence[i]["obj"]) >= .5
    views = load(root/"views/views.json")
    raw, records = {}, {}
    for key in MODELS:
        item = load(root/"blind"/(key+".json"))
        rows = item.pop("rows")
        active = {v["i"] for v in views if "moves" in v}
        for r, v in zip(rows, views, strict=True):
            i = r["i"]
            require(i == v["i"] and i in hits and old[i]["sha"] == r["sha"] and
                    old[i]["h"] == v["h"] and old[i]["state"] == 3 and
                    set(r["votes"]) == (set(ARMS) if i in active else {"B"}), "prediction order")
        records[key] = {r["i"]: r for r in rows}
        raw[key] = item
    results = {}
    for panel, indices in INDEX.items():
        selected = [v for v in views if v["i"] in indices and "moves" in v]
        stats = dict(n=len(indices), active=len(selected), layout=locations(selected))
        gains = []
        for m in MODELS:
            report, delta = metrics(m, indices, old, truth, hits, records[m])
            stats[m] = report
            gains.append(delta)
            print(panel, m, {k: v["side"] for k, v in report["counts"].items()})
        a, b = gains
        stats["repeat"] = dict(shared_gain=int(((a > 0) & (b > 0)).sum()),
                               shared_harm=int(((a < 0) & (b < 0)).sum()),
                               opposite=int((a*b < 0).sum()))
        results[panel] = stats
    dump(out, dict(panels=results, capture=raw, seed=SEED, draws=10000, pins=dict(
         decisions=pin, **info, locked=LOCKED, labels=LABELS, scoring=digest(Path(__file__)))))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in "prev frozen root pin out".split():
        cli.add_argument(name, type=str if name == "pin" else Path)
    run(*vars(cli.parse_args()).values())
