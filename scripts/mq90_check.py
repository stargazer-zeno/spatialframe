"""Independently replay MQ90 geometry, archived answers, summaries and gates.

python -B scripts/mq90_check.py LOCKED SCORE NEW_JSON
Uses sibling MQ83/84/87 blind archives by digest. Training labels and the
cross-person reuse flag are inputs. No image, source annotation or model access.
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path

import numpy as np

LOCK = "f9be143c4a8cf8ad1f3c6ca251f705a799b9b23f5386beffd6c303e789815f3d"
SEED = 20261227
MODELS = ("q4", "q8")
SIZE = {"source": (112, 28), "transfer": (242, 25), "crossed": (68, 17)}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def geometry(v):
    """Use anatomical channels directly and compare intersection to union exactly."""
    w, h = v["size"]
    a, b = v["wrists"]
    check(all(map(isfinite, a+b)), "nonfinite wrist")
    sides = [s for s, (x, y, c) in zip((-1, 1), (a, b))
             if c >= .5 and 0 <= x < w and 0 <= y < h]
    state = sum(sides)
    order = 0
    if len(sides) == 2:
        order = (1 if a[0] < b[0] else -1) if a[0] != b[0] else 0
        state = 3 if order else 2
    boxes = list(map(tuple, v["pool"]))
    check(boxes == sorted(set(boxes)) and all(0 <= l < r <= w and 0 <= t < u <= h
                                               for l, t, r, u in boxes), "candidate pool")
    target = tuple(v["obj"]) if v["obj"] is not None else None
    check(target is None or target in boxes, "target missing")
    distant = set()
    votes, centers = {}, {}
    if target is not None:
        x1, y1, x2, y2 = target
        px, py, qx, qy = v["person"]
        for box in boxes:
            l, t, r, u = box
            intersection = max(0, min(r, x2)-max(l, x1))*max(0, min(u, y2)-max(t, y1))
            if 3*intersection < (r-l)*(u-t)+(x2-x1)*(y2-y1):
                distant.add(box)
            if state != 3:
                continue
            costs = []
            for x, y, _ in (a, b):
                dx, dy = x-min(r, max(l, x)), y-min(u, max(t, y))
                costs.append((dx*dx+dy*dy, (x-(l+r)/2)**2+(y-(t+u)/2)**2))
            votes[box] = (costs[0] > costs[1]) - (costs[1] > costs[0])
            centers[box] = (l+r-px-qx)**2+(t+u-py-qy)**2
    closest = [box for box, d in centers.items() if d == min(centers.values())]
    signs = set(votes.values())
    actual = votes.get(target, 0)
    return dict(state=state, h=order, boxes=len(boxes), linked=target is not None,
                far=bool(distant), split=1 in signs and -1 in signs,
                opposite=bool(actual and any(votes[k] == -actual for k in distant)),
                T=actual, P=votes[closest[0]] if len(closest) == 1 else 0,
                U=next(iter(signs)) if len(signs) == 1 else 0)


def archive(root, suffix, pin):
    folders = [p.parent for p in root.glob("*_"+suffix+"/blind/seal.json") if digest(p) == pin]
    check(len(folders) == 1, "missing or duplicate archive "+suffix)
    folder = folders[0]
    files = json.loads((folder/"seal.json").read_bytes())["files"]

    def read(stem):
        path = folder/(stem+".npz")
        check(digest(path) == files[path.name], "archived array")
        with np.load(path, allow_pickle=False) as d:
            return {k: d[k].tolist() for k in d.files}
    return read


def history(panel, rows, readers):
    first, second, third = readers
    cross = panel == "crossed"
    if not cross:
        meta = first(panel)
        for key, field in (("state", "state"), ("hand", "h"), ("group", "name")):
            check(meta[key] == [r[field] for r in rows], "pose archive")
    for model in MODELS:
        d = third(model) if cross else first(panel+"_"+model)
        extra = second("transfer_"+model) if panel == "transfer" else d
        for i, r in enumerate(rows):
            if cross:
                check((r["state"], r["h"]) == (d["state"][i], d["wrist"][i]), "crossed pose")
            direct = d["D" if cross else "direct"][i]
            action = d["action_L" if cross else "action"][i]
            state = r["state"]
            base = action*r["h"] if state == 3 else state if abs(state) == 1 else direct
            check(base == d["L" if cross else "hand"][i], "pose decoding")
            saved = dict(D=direct, L=base)
            if panel != "source":
                for k in "NE":
                    saved[k] = extra[k][i]
                    check(state == 3 or saved[k] == base, "historical fallback")
            check(saved == r[model] and set(saved.values()) <= {-1, 1}, "archived prediction")


def table(hits, ab, idx):
    a, b = ab
    c = Counter((hits[a][i], hits[b][i]) for i in idx)
    win, loss = c[True, False], c[False, True]
    return dict(n=len(idx), candidate=c[True, True]+win, base=c[True, True]+loss,
                gain=win, harm=loss, both_wrong=c[False, False], either=len(idx)-c[False, False],
                net=win-loss)


def compare(hits, ab, groups, weights):
    a, b = ab
    info = table(hits, ab, range(len(hits[a])))
    sizes = np.array(list(map(len, groups)))
    delta = np.array([sum(int(hits[a][i])-int(hits[b][i]) for i in g) for g in groups])
    # Resample whole nouns via multiplicities, including repeated nouns across panels.
    draws = 100*(weights @ delta)/(weights @ sizes)
    omitted = [info["net"]-int(x) for x in delta]
    return dict(info, groups=len(groups), pp=round(100*info["net"]/info["n"], 3),
                macro_pp=round(float(100*np.mean(delta/sizes)), 3),
                interval=np.quantile(draws, [.025, .975]).round(3).tolist(),
                positive=int(sum(delta > 0)), negative=int(sum(delta < 0)),
                min_delete_net=min(omitted))


def summarize(rows, labels, name):
    names = sorted({r["name"] for r in rows})
    n, m = len(rows), len(names)
    check((n, m) == SIZE.get(name, (422, 53)), "panel size")
    groups = [[i for i, r in enumerate(rows) if r["name"] == noun] for noun in names]
    if name in ("source", "crossed"):
        for g in groups:
            check(len(g) == 4 and {(labels[i]["y"], labels[i]["order"]) for i in g}
                  == {(-1, -1), (-1, 1), (1, -1), (1, 1)}, "four cells")
    draws = np.random.default_rng(SEED).integers(0, m, size=(10000, m))
    weights = np.zeros_like(draws)
    np.add.at(weights, (np.arange(len(draws))[:, None], draws), 1)
    subsets = {k: [] for k in "pair multiple far split opposite rare usual unknown".split()}
    for i, (r, y) in enumerate(zip(rows, labels, strict=True)):
        check(y["y"] in (-1, 1) and y["order"] in (-1, 0, 1), "label domain")
        subsets[{1: "rare", -1: "usual", 0: "unknown"}[y["order"]]].append(i)
        if r["state"] == 3:
            subsets["pair"].append(i)
        if r["boxes"] >= 2:
            subsets["multiple"].append(i)
        for k in ("far", "split", "opposite"):
            if r[k]:
                subsets[k].append(i)
    support = {k: dict(n=len(ids), groups=len({rows[i]["name"] for i in ids}),
                       pairs=sum(rows[i]["state"] == 3 for i in ids)) for k, ids in subsets.items()}
    models = {}
    for model in MODELS:
        hits = {}
        for r, y in zip(rows, labels, strict=True):
            pred = r[model].copy()
            for k in "TPU":
                pred[k] = pred["L"] if r[k] == 0 else r[k]
            for k, v in pred.items():
                hits.setdefault(k, []).append(v == y["y"])
        tests = ["TL", "TP", "PL", "UL", "LD"]
        if name in ("transfer", "crossed"):
            tests += ["TN", "TE"]
        full = {ab: compare(hits, ab, groups, weights) for ab in tests}
        slices = {k: table(hits, "TL", idx) for k, idx in subsets.items()}
        selector = {}
        for limit in (1, 8):
            possible = full["TL"]["gain"] >= limit
            avoid = max(0, limit-full["TL"]["net"]) if possible else None
            selector[str(limit)] = dict(min_gains_if_no_harm=limit, attainable=possible,
                                        min_harms_to_avoid_if_all_gains=avoid)
        models[model] = dict(full=full, strata_TL=slices, selector=selector)
    pair = len(subsets["pair"])
    single = sum(abs(r["state"]) == 1 for r in rows)
    return dict(n=n, groups=m, linked=sum(r["linked"] for r in rows),
                reuse=dict(Counter(r["reuse"] for r in rows)),
                boxes=dict(Counter(str(r["boxes"]) for r in rows)),
                routes=dict(pair=pair, single=single, direct=n-single-pair),
                costs=dict(pose=n, L_inputs=2*(n-single), D_inputs=2*n),
                support=support, models=models)


def gates(panels):
    main = panels["transfer"]
    opp = main["support"]["opposite"]
    stats = [main["models"][k]["full"] for k in MODELS]
    transfer = min(x["TL"]["net"] for x in stats) >= 8 and min(
        x["TL"]["min_delete_net"] for x in stats) >= 1
    stress = min(panels["crossed"]["models"][k]["full"]["TL"]["net"] for k in MODELS) >= 0
    coverage = opp["groups"] >= 4 and opp["n"] >= 8
    gain = min(x["TP"]["net"] for x in stats) >= 1
    return dict(transfer=transfer, stress=stress, coverage=coverage, association_gain=gain,
                allow_detector=(transfer and stress) or (coverage and gain))


def run(locked, score, out):
    check(digest(locked/"seal.json") == LOCK, "decision lock")
    info = json.loads((locked/"seal.json").read_bytes())
    for file, pin in info["files"].items():
        check(digest(locked/file) == pin, "locked input")
    evidence, saved = (json.loads((locked/k).read_bytes()) for k in ("evidence.json", "decisions.json"))
    truth, summary = (json.loads((score/k).read_bytes()) for k in ("labels.json", "summary.json"))
    check((summary["seed"], summary["seal"], summary["protocol"]) == (SEED, LOCK, info["protocol"]),
          "score binding")
    check(len({v["sha"] for v in evidence}) == len(evidence) == len(truth) == 422, "coverage")
    readers = [archive(locked.resolve().parent.parent, k, pin) for k, pin in zip(
        ("mq83_mapping", "mq84_timing", "mq87_crossed"), info["archives"][:3], strict=True)]
    rows = []
    for r, v in zip(saved, evidence, strict=True):
        check((r["sha"], r["name"]) == (v["sha"], v["name"]), "row identity")
        check(r["reuse"] in ("same", "unique", "uncertain", "shared", "unlinked")
              and (r["reuse"] == "unlinked") == (v["obj"] is None), "reuse flag")
        computed = geometry(v)
        check(all(r[k] == value for k, value in computed.items()), "geometry mismatch")
        rows.append(dict(r, **computed))
    panels = {}
    start = 0
    for name, (size, _) in SIZE.items():
        end = start+size
        part = rows[start:end]
        check(all((r["i"], r["panel"]) == (i, name) for i, r in enumerate(part)), "panel order")
        history(name, part, readers)
        panels[name] = summarize(part, truth[start:end], name)
        start = end
    panels["all"] = summarize(rows, truth, "all")
    for name, result in panels.items():
        for field, value in result.items():
            check(summary["panels"][name][field] == value, name+" "+field)
    flags = gates(panels)
    check(flags == summary["gates"], "screening decision")
    intervals = sum(len(m["full"]) for p in panels.values() for m in p["models"].values())
    report = dict(verified=True, images=len(rows), historical=sum(len(r[k]) for r in rows for k in MODELS),
                  votes=3*len(rows), routed=3*len(rows)*len(MODELS), intervals=intervals,
                  gates=flags, summary_sha256=digest(score/"summary.json"))
    with out.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")
    print("MQ90 independent replay verified", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs=3, type=Path)
    run(*parser.parse_args().paths)
