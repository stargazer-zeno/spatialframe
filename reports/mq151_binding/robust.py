"""Sensitivity analyses on training panels, following robustness.md.

python -B reports/mq151_binding/robust.py RUNS TRIAL NEW
Consumes MQ151 inputs and first-pass predictions. Saves the new decisions and
parameters locally, then writes aggregate results without subject identifiers.
"""
import argparse
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"scripts"))
from mq8_data import dump, digest
from mq77_inputs import load, seal, MODELS
from mq77_policy import require
import mq151_data as data
import mq151_rank as rank
import mq151_stats as stats
from mq151_run import version

PIN = "b643bfc4d8142876a5d05840d5eeae92389a42cae5ba0ae103043f8c5872786e"


def personwise(items, refs):
    groups = np.asarray([r["group"] for r in refs])
    states, pred = [], [None]*len(items)
    known = groups[:len(items)]
    require(len(set(groups)) == len(set(known)) == 23, "participant coverage")
    for who in np.unique(groups):
        train = np.flatnonzero(known != who)
        require(len(set(known[train])) == 22 and who not in known[train], "person leakage")
        fitted = rank.fit(items, refs, train)
        states.append(dict(person=who.item(), state=fitted))
        for i in np.flatnonzero(known == who):
            require(pred[i] is None, "duplicate frame")
            pred[i] = rank.decide(items[i], fitted)
    require(all(pred), "missing frame")
    return pred, states


def influence(pred, refs, pairs):
    values = []
    for i, r in enumerate(refs):
        if i < len(pred):
            values.append([int(stats.hit(r, pred[i][k])[2]) for k in "FA"])
        else:
            values.append([0, 0])
    values = np.array(values)
    a, b = np.asarray(pairs).T
    group = np.array([r["group"] for r in refs])
    result = {}
    for name, hits, owners in (("single", values, group), ("paired", values[a]*values[b], group[a])):
        delta = hits[:, 0]-hits[:, 1]
        member = np.array([sum(delta[owners == p]) for p in np.unique(owners)])
        leave = member.sum()-member
        result[name] = dict(up=int(sum(member > 0)), down=int(sum(member < 0)), total=int(sum(delta)),
                            minimum=int(leave.min()), maximum=int(leave.max()))
    return result


def adapt(external, truth):
    source = external["source"]
    target = external["transfer"]
    require(set(x["sha"] for x in source).isdisjoint(x["sha"] for x in target), "photo overlap")
    require(set(r["group"] for r in truth["source"]).isdisjoint(
        r["group"] for r in truth["transfer"]), "noun overlap")
    train = [i for i, r in enumerate(truth["source"]) if r["clean"]]
    require(len(train) == 108 and len(target) == 242, "panel mismatch")
    fitted = rank.fit(source, truth["source"], train)
    n = sum(rank.available(source[i]) for i in train)
    return [rank.decide(x, fitted) for x in target], fitted, n


def main(root, trial, out):
    code = version()
    old = seal(trial/"fit", PIN)
    require(code == old["code"] == seal(trial/"inputs", old["inputs"])["code"], "study identity")
    items = load(trial/"inputs/inputs.json")
    original = load(trial/"fit/answers.json")
    vis = items.pop("visor")
    refs, pairs = data.visor_truth(root, vis)
    out.mkdir()
    answers, states = personwise(vis, refs)
    truth = data.hico_truth(root, items)
    transferred, weights, n = adapt(items, truth)
    dump(out/"local.json", dict(visor=answers, states=states, transfer=transferred, weights=weights))
    plan = Path(__file__).with_name("robustness.md")
    dump(out/"seal.json", dict(plan=digest(plan), parent=PIN, reader=digest(Path(__file__)),
                               files={"local.json": digest(out/"local.json")}))
    rec = load(out/"local.json")
    results = dict(locked=digest(out/"seal.json"), source=dict(n=108, active=n, fits=weights["counts"]),
                   visor=stats.panel(vis, refs, rec["visor"], pairs=pairs),
                   original=influence(original["visor"], refs, pairs),
                   held=influence(rec["visor"], refs, pairs))
    for m, model in enumerate(MODELS):
        for clean in (False, True):
            results[model+("_clean" if clean else "")] = stats.panel(
                items["transfer"], truth["transfer"], rec["transfer"], model=m, clean=clean)
    require(version() == code, "changed during sensitivity check")
    for panel in ("visor", "q4", "q8"):
        v = results[panel]
        print(panel, v["n"], {k: t["hits"][2] for k, t in v["arms"].items()})
    print("paired", results["visor"]["paired"]["hits"])
    print("original", results["original"], "held", results["held"])
    dump(out/"sensitivity.json", results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "trial", "out"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    main(a.root, a.trial, a.out)
