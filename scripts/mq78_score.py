"""Score MQ78 frozen automatic policies and perform matched placement diagnostics.

python -B scripts/mq78_score.py MQ57 MQ58 MQ60 MQ61 BASE MQ69 PREDICTIONS NEW
Reads the original training labels only after checking prediction provenance.
"""
import argparse
from pathlib import Path

import numpy as np
from mq8_data import digest, dump
from mq58_capture import JOBS
from mq61_score import array
from mq69_score import truth
from mq77_inputs import MODELS, SEALS, VIEWS, seal, load, binary
from mq77_factor import compare
from mq77_policy import require
from mq78_agent import POLICIES
from mq78_predict import signature, MQ69
from mq78_match import paired


def transition(a, b, y, group, mask, interval=True):
    left = a[mask] == y[mask]
    right = b[mask] == y[mask]
    tag = group[mask]
    n = len(tag)
    cells = np.bincount(2*left.astype(int)+right, minlength=4)
    wrong, gain, harm, ok = cells.tolist()
    delta = gain-harm
    details = {"n": n, "before": harm+ok, "after": gain+ok, "gain": gain, "harm": harm,
               "wrong": wrong, "ok": ok, "net": delta, "groups": len(set(tag)),
               "gained_groups": len(set(tag[~left & right])),
               "ties": [int((p[mask] == 0).sum()) for p in (a, b)]}
    if interval and len(set(tag)) > 1:
        d = compare(right, left, tag)
        require(all(d[k] == details[k] for k in ("net", "gain", "harm")), "bootstrap sign")
        details.update(pp=d["pp"], ci=d["ci"], leave_group_net=d["leave_one_noun"])
    return details


def replace(d, p):
    valid, error = p["valid"], p["errors"][:, 0]
    sized = p["same"] & p["order"]
    groups = dict(all=np.ones(len(error), bool), matched=valid, tight=valid & (error < .1),
                  medium=valid & (error >= .1) & (error < .5), far=valid & (error >= .5),
                  located=valid & (error < .5), same_radius=valid & p["same"],
                  same_order=valid & p["order"], clean=valid & sized,
                  identity_error=valid & ~p["identity"], identity_ok=valid & p["identity"])
    full = {k: transition(d["B"], p["given"], p["y"], p["group"], m)
            for k, m in groups.items()}
    act = {k: transition(p["act"], p["gact"], p["target"], p["group"], m)
           for k, m in groups.items() if k != "all"}
    mask = p["near"] != 0
    within = {k: transition(p["farther"], p["closer"], p["y"], p["group"], m)
              for k, m in dict(paired=mask, same_radius=mask & p["equal"],
                               F_nearer=p["near"] > 0, R_nearer=p["near"] < 0).items()}
    within.update(compatible=int(p["compatible"].sum()),
                  ties=int((p["compatible"] & ~mask).sum()))
    gate = dict(net=full["matched"]["net"] >= 3, groups=full["matched"]["gained_groups"] >= 3,
                clean=full["clean"]["net"] > 0, nearer=within["paired"]["net"] > 0)
    return dict(final=full, action=act, within=within, gate=gate)


def metrics(d, y, group, part):
    masks = dict(all=np.ones(len(y), bool), changed=d["changed"], retained=~d["changed"],
                 original_pair=d["h"] != 0, order_changed=d["changed"] & (d["h"] != d["g"]),
                 single=d["single"] != 0, direct=(d["single"] == 0) & (d["h"] == 0))
    if part is not None:
        masks.update({k: part == k for k in ("hand", "foot", "leg")})
        masks["lower"] = part != "hand"
    results = {}
    for name, mask in masks.items():
        results[name] = dict(n=int(mask.sum()), changed=int((mask & d["changed"]).sum()),
                             calls=int(d["calls"][mask].sum()),
                             pooled_calls=int((d["calls"]+2*d["changed"])[mask].sum()),
                             baseline=int((d["B"][mask] == y[mask]).sum()))
        for k in POLICIES[1:]:
            results[name][k] = transition(d["B"], d[k], y, group, mask,
                                          name in ("all", "changed", "hand", "lower"))
    return results, masks


def common(bank, masks, y):
    """Partition baseline misses without treating any sampled rival as an oracle."""
    wrong = [b["B"] != y for b in bank]
    fail = wrong[0] & wrong[1]
    same = [b["V"] != y for b in bank]
    invalid = fail & same[0] & same[1]
    return {k: dict(n=int(m.sum()), both_B_wrong=int((m & fail).sum()),
                    both_BV_wrong=int((m & invalid).sum()),
                    all_five_wrong=int((m & np.logical_and.reduce(
                        [b[t] != y for b in bank for t in POLICIES])).sum()),
                    model_BV_wrong=[int((m & w & v).sum()) for w, v in zip(wrong, same)])
            for k, m in masks.items()}


def transfer(new, t):
    raw = load(new/"score/records.json")
    held = t["block"] == 1
    indices = t["row"][held]
    d = raw["q4"]
    n = len(d)
    require(n == 242 and len(set(indices)) == 114, "transfer denominator")
    y = binary([r["y"] for r in d])
    counts = np.array([r["n"] for r in d])
    dual = np.array([r["used"] and r["n"] == 2 for r in d])
    usable = np.zeros(n, bool)
    usable[indices] = True
    located = np.zeros(n, bool)
    located[indices] = t["located"][held]
    np.testing.assert_array_equal(t["y"][held], y[indices])
    require(np.all(dual[indices]), "held strata")
    scores = []
    for key in MODELS:
        rows = raw[key]
        require(len(rows) == n and all(a[k] == b[k] for a, b in zip(rows, d)
                for k in ("name", "y", "n", "used", "wrist")), "same population")
        require(all(rows[i]["check"]["unique"] and rows[i]["check"]["located"] == located[i]
                    for i in indices), "reference check")
        scores.append(binary([r["pred"]["A"] for r in rows]))
    a, b = scores
    masks = dict(all=np.ones(n, bool), dual=dual, aligned=usable, located=located,
                 displaced=usable & ~located, unknown=dual & ~usable, single=counts == 1,
                 none=counts == 0, tied_x=(counts == 2) & ~dual)
    return {k: dict(n=int(m.sum()), q4=int((m & (a == y)).sum()), q8=int((m & (b == y)).sum()),
                    both_wrong=int((m & (a != y) & (b != y)).sum())) for k, m in masks.items()}


def agent_gate(old, mir):
    return {k: dict(overall=100*mir["all"][k]["net"] >= 2*mir["all"]["n"],
                    hands=mir["hand"][k]["net"] >= 0, lower=mir["lower"][k]["net"] >= 0,
                    source=old["all"][k]["net"] >= 0,
                    fixed=mir["all"][k]["after"] >= mir["all"]["V"]["after"])
            for k in ("X0", "X1")}


def run(old, mid, new, prior, base, agent, predictions, out):
    meta = seal(predictions, digest(predictions/"seal.json"))
    require(all(meta[k] == v for k, v in signature().items()) and
            set(meta["files"]) == {k+"_"+s+".npz" for k in MODELS for s in ("old", "mirror")},
            "prediction integrity")
    seal(agent/"data", MQ69)
    for root, pin in zip((old, mid, new), SEALS):
        seal(root/"score", pin)
    t, targets = truth(base, prior, agent)
    y, group, _, part = targets["mirror"]
    ids = array(agent/"data/meta.npz")["ids"]
    views, jobs = load(old/"blind/views.json", VIEWS[0]), load(mid/"geometry/jobs.json", JOBS)
    out.mkdir()
    models, cohort, mirror, pairs = {}, [], [], []
    for key in MODELS:
        h, m = [array(predictions/(key+"_"+s+".npz")) for s in ("old", "mirror")]
        np.testing.assert_array_equal(m["ids"], ids)
        p = paired(views, jobs, load(old/"score"/(key+".json")), load(mid/"score"/(key+".json")), h)
        np.savez(out/(key+"_matched.npz"), **p)
        r = replace(h, p)
        ah, oh = metrics(h, p["y"], p["group"], None)
        am, om = metrics(m, y, group, part)
        models[key] = dict(replacement=r, old=ah, mirror=am, gate=agent_gate(ah, am))
        cohort.append(h)
        mirror.append(m)
        pairs.append(p)
        for name, rec in (("HICO", ah), ("MirrorQA", am)):
            print(key, name, rec["all"]["baseline"],
                  {k: rec["all"][k]["after"] for k in POLICIES[1:]})
        for subset in (r["final"]["matched"], r["final"]["clean"], r["within"]["paired"]):
            print(key, *(subset[k] for k in ("n", "before", "after", "gain", "harm", "wrong")))
    for k in ("group", "target", "y", "valid", "identity", "errors", "near"):
        np.testing.assert_array_equal(pairs[0][k], pairs[1][k])
    valid = pairs[0]["valid"]
    supplied_miss = [valid & (b["B"] != p["y"]) & (p["given"] != p["y"])
                     for p, b in zip(pairs, cohort)]
    summary = dict(models=models, transfer=transfer(new, t),
                   shared_G_R=int(np.logical_and.reduce(supplied_miss).sum()),
                   old=common(cohort, oh, pairs[0]["y"]), mirror=common(mirror, om, y),
                   pilot=all(all(z["replacement"]["gate"].values()) for z in models.values()),
                   agent=all(all(g.values()) for z in models.values() for g in z["gate"].values()))
    np.savez(out/"targets.npz", y=y, group=group, part=part)
    dump(out/"summary.json", summary)
    print(summary["pilot"], summary["agent"], summary["shared_G_R"])
    print("all", summary["mirror"]["all"], "changed", summary["mirror"]["changed"])
    print(summary["transfer"]["all"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("old", "mid", "new", "prior", "base", "agent", "predictions", "out"):
        cli.add_argument(name, type=Path)
    run(**vars(cli.parse_args()))
