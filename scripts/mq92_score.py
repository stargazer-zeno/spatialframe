"""Compare preregistered MQ92 conditions after blind decoding, training data only.

python -B scripts/mq92_score.py BASE MQ91 DECODE PIN NEW
Writes public aggregate results plus local-only fold coefficients and margins.
"""
import argparse
from pathlib import Path
import numpy as np

from mq8_data import digest, dump
from mq30_data import plan, labels, LOWER
from mq77_inputs import load, seal
from mq77_policy import require
from mq91_score import limits
from mq91_stats import SEED, PARTS, compare, factorial
from mq91_views import active
from mq92_capture import design, INPUTS, PLAN
from mq92_fit import diagnostics
import mq92_decode


def gates(overall, paired, main, nonfoot):
    tests = dict(beat_E=overall["C_E"]["lower_positive"],
                 question_binding=main["binding"]["interaction"]["lower_positive"],
                 controls=all(paired["C_"+k]["net"] > 0 for k in "XMGR")
                 and main["shift"]["placement"]["net"] > 0,
                 nonfoot=nonfoot["binding"]["interaction"]["net"] > 0 and nonfoot["C_E"]["net"] > 0)
    return dict(**tests, keep=all(tests.values()))


def panel(d, y, g, mask):
    return {"C_"+k: compare(d["C"][mask], d[k][mask], y[mask], g[mask]) for k in "ELDXMRG"}


def table(d, y, group, mask):
    target, g = y[mask], group[mask]

    def block(order):
        return factorial(np.column_stack([d[k][mask] for k in order]), target, g)

    return dict(binding=block("CWXJ"), shift=block("CWTK"),
                C_E=compare(d["C"][mask], d["E"][mask], target, g))


def audit_geometry(ans, mask):
    a = [x["geom"] for x, ok in zip(ans, mask) if ok]
    return dict(n=len(a), overlap=sum(x["overlap"] > 0 for x in a),
                majority=sum(x["overlap"] >= 5 for x in a), same=sum(x["overlap"] == 9 for x in a),
                cross=sum(x["cross"] for x in a), moved_overlap=sum(bool(x["moved_overlap"]) for x in a),
                moved_self=sum(bool(x["moved_self"]) for x in a))


def evaluate(rows, ans, y):
    require(len(ans) == len(rows) == len(y) and all(a["i"] == r["i"] for a, r in zip(ans, rows)), "panel")
    parts, g, dy = [np.asarray([r[k] for r in rows]) for k in ["part", "linked", "dy"]]
    pair = np.array([bool(r["xy"]) for r in rows])
    main = np.array([active(r) for r in rows])
    require((len(y), pair.sum(), main.sum(), len(set(g[main]))) == (609, 435, 399, 90), "coverage")
    d = {k: np.array([a["pred"].get(k, 0) for a in ans]) for k in "CXMRGTWJKELD"}
    require(all(all(k in a["pred"] for k in ("CXMRGELD"+("TWJK" if on else "")))
                for a, on in zip(ans, main)), "treatments")
    v = {k: np.array([np.mean(a["strength"].get(k, (0., 0.))) for a in ans]) for k in d}
    require([(d[k] == y).sum() for k in "DLE"] == [316, 408, 414], "historical controls")
    cross = np.array([bool(a["geom"] and a["geom"]["cross"]) for a in ans])
    overlap = np.array([bool(a["geom"] and a["geom"]["overlap"]) for a in ans])
    equal = np.array([a["lengths"].get("C") == a["lengths"].get("W") for a in ans])
    masks = dict(up=dy < 0, down=dy > 0, disjoint=~overlap, overlap=overlap, across_tile=cross,
                 within_tile=~cross, same_length=equal)
    panels = dict(all=np.ones(len(y), dtype=bool), pairs=pair, eligible=main)
    for k in PARTS:
        panels[k] = masks[k] = parts == k
        masks["without_"+k] = parts != k
    all_rows = {k: panel(d, y, g, use) for k, use in panels.items()}
    primary = table(d, y, g, main)
    subsets = {k: table(d, y, g, use & main) for k, use in masks.items()}
    tests = gates(all_rows["all"], all_rows["pairs"], primary, subsets["without_foot"])
    fit, params = diagnostics(rows, v, y, g, pair, d["D"])
    tests["learn_swap"] = tests["keep"] and fit["all_lower_positive"]
    checks = {}
    for step in (.0625, .125, .25, .5, 1.0):
        checks[str(step)] = dict(
            C_E=limits(np.column_stack([v[k][pair] for k in "CE"]), y[pair], [1, -1], step),
            binding=limits(np.column_stack([v[k][main] for k in "CXWJ"]), y[main], [1, -1, -1, 1], step))
    geom = {k: audit_geometry(ans, use & pair) for k, use in panels.items() if k != "all"}
    geom.update({"active_"+k: audit_geometry(ans, main & (parts == k)) for k in PARTS})
    return dict(panels=all_rows, main=primary, gates=tests, training=fit), dict(
        subsets=subsets, geometry=geom, perturbation=checks), params


def run(base, history, decode, pin, out):
    meta = seal(decode, pin)
    require(meta["inputs"] == INPUTS and meta["previous"] == mq92_decode.PAST and meta["plan"] == PLAN
            and meta["code"] == digest(Path(mq92_decode.__file__)), "not frozen")
    rows = design(history/"inputs")
    ans = load(decode/"decisions.json")
    original, idx, folds, parts = plan(base)
    ids = [r["i"] for r in rows]
    for r, i in zip(rows, ids):
        require(original[i]["sha"] == r["photo"]["sha"] and original[i]["question"] == r["question"]
                and r["fold"] == folds[i] and parts[i] == r["part"], "label join")
    y = (labels(idx, ("hand",))+labels(idx, LOWER))[ids]
    require(np.isin(y, [-1, 1]).all(), "binary task")
    summary, sensitivity, private = evaluate(rows, ans, y)
    out.mkdir()
    dump(out/"folds.json", private)
    dump(out/"sensitivity.json", sensitivity)
    dump(out/"summary.json", dict(**summary, protocol=PLAN, seed=SEED, decisions=pin))
    print((out/"summary.json").resolve())
    print("MirrorQA train, 609, C minus E in pp", summary["panels"]["all"]["C_E"])
    print("399, interaction in pp", summary["main"]["binding"]["interaction"])
    print(summary["gates"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for key in "base history decode pin out".split():
        ap.add_argument(key, type=str if key == "pin" else Path)
    run(**vars(ap.parse_args()))
