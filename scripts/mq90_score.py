"""Summarize sealed MQ90 decisions on old HICO training panels.

python -B scripts/mq90_score.py LOCKED MQ23 MQ57 MQ60 MQ87 NEW
Writes aggregate paired comparisons, a screening decision and local labels.
"""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from mq8_data import dump, digest, read
from mq57_prepare import PANEL as SOURCE
from mq77_inputs import load, seal, MODELS
from mq77_policy import require
from mq90_inputs import PLAN, PROTOCOL, SIZES, PANEL

LINKS = "0767ec56b9f80bf1d0eccf08b132df0420bbff1268ed5876444d872064ebd467"
PEOPLE = "0f3587d8a2ccefe35b2c6a494cea20ebe844db13e0c6bf9d9e78aca5b0c8c038"
TRUTH = "1c3d87649cda57a22752f96b57e256d7e6c49b0888f0b42a6ad0581f954f5fff"
LOCKED = "f9be143c4a8cf8ad1f3c6ca251f705a799b9b23f5386beffd6c303e789815f3d"
SEED = 20261227
HIST = {"source": ((67, 90), (56, 82)), "transfer": ((159, 195, 195, 193), (129, 178, 189, 177)),
        "crossed": ((38, 58, 54, 56), (34, 54, 59, 57))}


def labels(rows, evidence, old, first, second, last):
    require(digest(old/"main/links.jsonl") == LINKS, "links")
    require(digest(old/"main/people.jsonl") == PEOPLE, "people")
    people = {p["person"]: p for p in read(old/"main/people.jsonl")}
    links = read(old/"main/links.jsonl")
    seal(last/"panel", PANEL)
    panels = dict(source=load(first/"panel/rows.json", SOURCE),
                  transfer=load(second/"panel/truth.json", TRUTH),
                  crossed=load(last/"panel/answers.json"))
    for r, v in zip(rows, evidence, strict=True):
        panel, i = r["panel"], r["i"]
        y = panels[panel][i]
        require(r["sha"] == y["sha"] == v["sha"], "label order")
        if panel == "source":
            t = links[y["index"]]
            require(t["name"] == y["name"] == r["name"] and t["human"] == v["person"]
                    and y["obj"] == t["obj"] and (not r["linked"] or v["obj"] == t["obj"]), "source")
            actor, points, side = t["pose"], y["points"], t["side"]
            pose = people[actor]
            require(pose["photo"] == v["file"] and pose["points"] == points
                    and pose["left"] in (0, 1), "source screen order")
            if pose["left"] == 1:
                points = points[::-1]
        elif panel == "transfer":
            actor, points, side = y["person_id"], y["points"], y["side"]
        else:
            require(y["noun"] == r["name"] and not y["evidence_verified"], "crossed")
            actor, points, side = y["person_id"], y["wrists"], y["y"]
        require(side in (0, 1) and (not r["linked"] or v["actor"] == actor), "identity")
        a, b = points
        order = (int(a[0] < b[0]) - int(a[0] > b[0])) if a and b else 0
        yield dict(y=2*side-1, order=order)


def counts(candidate, base, y):
    a, b = candidate == y, base == y
    win, loss = int((a & ~b).sum()), int((~a & b).sum())
    return dict(n=len(y), candidate=int(a.sum()), base=int(b.sum()), gain=win, harm=loss,
                both_wrong=int((~a & ~b).sum()), either=int((a | b).sum()), net=win-loss)


def paired(candidate, base, y, groups):
    stats = counts(candidate, base, y)
    codes, g, n = np.unique(groups, return_inverse=True, return_counts=True)
    size = len(codes)
    delta = (candidate == y).astype(int) - (base == y)
    totals = np.bincount(g.reshape(-1), weights=delta)
    require(size > 1 and len(candidate) == len(groups), "group size")
    idx = np.random.default_rng(SEED).integers(size, size=(10000, size))
    samples = 100*totals[idx].sum(1)/n[idx].sum(1)
    return dict(**stats, groups=size, pp=round(100*stats["net"]/len(y), 3),
                macro_pp=round(float(100*np.mean(totals/n)), 3),
                interval=np.percentile(samples, [2.5, 97.5]).round(3).tolist(),
                positive=int((totals > 0).sum()), negative=int((totals < 0).sum()),
                min_delete_net=int(stats["net"] - totals.max()))


def hurdle(gain, harm, required):
    """Best-case requirements at two extremes of a hypothetical selector."""
    return dict(min_gains_if_no_harm=required, attainable=gain >= required,
                min_harms_to_avoid_if_all_gains=max(0, harm-gain+required) if gain >= required else None)


def panel_summary(rows, truth, panel):
    y = np.array([r["y"] for r in truth])
    order = np.array([r["order"] for r in truth])
    name, state, boxes = [np.array([r[k] for r in rows]) for k in ("name", "state", "boxes")]
    if panel in SIZES:
        require((len(y), len(set(name))) == SIZES[panel], "group size")
    pair = state == 3
    single = abs(state) == 1
    masks = dict(pair=pair, multiple=boxes > 1, far=np.array([r["far"] for r in rows]),
                 split=np.array([r["split"] for r in rows]), opposite=np.array([r["opposite"] for r in rows]),
                 rare=order == 1, usual=order == -1, unknown=order == 0)
    support = {k: dict(n=int(ix.sum()), groups=len(set(name[ix])), pairs=int(pair[ix].sum()))
               for k, ix in masks.items()}
    methods = "DL" if panel in ("source", "all") else "DLNE"
    models = {}
    for j, key in enumerate(MODELS):
        d = {k: np.array([r[key][k] for r in rows]) for k in methods}
        if panel in SIZES:
            require(tuple(int((p == y).sum()) for p in d.values()) == HIST[panel][j], "archive score")
        for k in "TPU":
            d[k] = np.array([r[k] or r[key]["L"] for r in rows])
            np.testing.assert_array_equal(d[k][~pair], d["L"][~pair])
        contrasts = ["TL", "TP", "PL", "UL", "LD"]
        if "N" in d:
            contrasts.extend(["TN", "TE"])
        full = {ab: paired(d[a], d[b], y, name) for ab in contrasts for a, b in [ab]}
        slices = {k: counts(d["T"][ix], d["L"][ix], y[ix]) for k, ix in masks.items()}
        w, l = full["TL"]["gain"], full["TL"]["harm"]
        hurdle_info = {str(n): hurdle(w, l, n) for n in (1, 8)}
        models[key] = dict(full=full, strata_TL=slices, selector=hurdle_info)
    return dict(n=len(rows), groups=len(set(name)), linked=sum(r["linked"] for r in rows),
                reuse=dict(Counter(r["reuse"] for r in rows)), boxes=dict(Counter(map(int, boxes))),
                routes=dict(pair=int(pair.sum()), single=int(single.sum()), direct=int((~(pair | single)).sum())),
                costs=dict(pose=len(rows), L_inputs=int(2*(~single).sum()), D_inputs=2*len(rows)),
                support=support, models=models)


def screen(panels):
    main = panels["transfer"]
    support = main["support"]["opposite"]
    a = [main["models"][k]["full"] for k in MODELS]
    stress = [panels["crossed"]["models"][k]["full"]["TL"] for k in MODELS]
    location = all(m["TL"]["net"] >= 8 and m["TL"]["min_delete_net"] > 0 for m in a)
    stable = all(m["net"] >= 0 for m in stress)
    coverage = support["n"] >= 8 and support["groups"] >= 4
    attribution = all(m["TP"]["net"] > 0 for m in a)
    return dict(transfer=location, stress=stable, coverage=coverage, association_gain=attribution,
                allow_detector=(location and stable) or (coverage and attribution))


def run(locked, old, first, second, last, out):
    info = seal(locked, LOCKED)
    require(info["protocol"] == digest(PROTOCOL) == PLAN, "protocol")
    rows, evidence = (load(locked/k) for k in ("decisions.json", "evidence.json"))
    truth = list(labels(rows, evidence, old, first, second, last))
    panels = {}
    for panel in [*SIZES, "all"]:
        selected = [(r, t) for r, t in zip(rows, truth, strict=True) if panel in (r["panel"], "all")]
        panels[panel] = panel_summary(*zip(*selected), panel)
        x = panels[panel]
        print(panel, x["linked"], x["boxes"], x["support"]["opposite"], x["reuse"])
        for k in MODELS:
            v = x["models"][k]["full"]
            print(k, v["TL"], "P", v["PL"]["candidate"], "U", v["UL"]["candidate"])
    gates = screen(panels)
    out.mkdir()
    dump(out/"labels.json", truth)
    dump(out/"summary.json", dict(panels=panels, gates=gates, seal=LOCKED, protocol=PLAN, seed=SEED))
    print(gates)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for field in "locked mq23 mq57 mq60 mq87 out".split():
        ap.add_argument(field, type=Path)
    run(*vars(ap.parse_args()).values())
