"""Measure sealed MQ49 decisions against training labels only.

python -B scripts/mq49_score.py BASE ARCHIVE MQ37 SEALED NEW_DIR
Outputs full local diagnostics and compact aggregate JSON by cohort.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from mq8_data import dump
from mq16_fit import load, require
from mq23_transfer import verify
from mq25_score import sign
from mq30_data import components, labels, LOWER, plan
from mq35_measure import decision, score, compare
from mq35_swap import CONDITIONS
from mq39_inputs import rows
from mq41_score import bootstrap
from mq46_pairs import pairs, aggregate, compare as paired
from mq49_cross import MODELS, SCENES, PINS, source

CONTROLS = ("M", "color", "option", "SA_high", "BBh")
REPORT = (*CONTROLS, "shared_color", "H", "P")


def validate(folder):
    seal = load(folder/"seal.json")
    names = {n+"_"+m+".npz" for k in PINS for n in SCENES[k] for m in MODELS}
    require(seal["code"] == source() and seal["inputs"] == PINS and
            seal["subject_verified"] is False and set(seal["files"]) == names, "seal")
    verify(folder, seal["files"])


def pair_summary(e, p, y, clusters):
    if not len(e):
        return dict(n=0)
    i, j, q = e.T
    _, first = np.unique(q, return_index=True)
    group = clusters[i[first]]
    require(np.array_equal(clusters[i], clusters[j]) and
            all(len(set(clusters[i[q == k]])) == 1 for k in set(q)), "cluster")
    def correct(k):
        return (p[k][i] == y[i, None]) & (p[k][j] == y[j, None])
    by = {k: aggregate(correct(k).mean(1), q) for k in REPORT}
    contrast = {k: paired(by["P"]-by[k], group) for k in CONTROLS}
    def flipped(a):
        return (a[:, ::2] != a[:, 1::2]).any(1)
    x, z = flipped(p["M"][i]), flipped(p["M"][j])
    h, u = p["h"], p["u"]
    action = sign(u.mean(1)*h)
    valid = (h[i] != 0) & (h[j] != 0)
    examined = {}
    for k, mask in (("same", valid & (h[i] == h[j])), ("opposite", valid & (h[i] != h[j])),
                    ("missing", ~valid)):
        subset = dict(n=int(mask.sum()), prompts=len(set(q[mask])))
        if mask.any():
            subset["both"] = {a: float(aggregate(correct(a)[mask].mean(1), q[mask]).mean())
                              for a in ("M", "P", "BBh", "H")}
            if k != "missing":
                both = (action[i] == y[i]) & (action[j] == y[j])
                subset["action_both"] = int(both[mask].sum())
                subset["action_rate"] = float(aggregate(both[mask], q[mask]).mean())
        examined[k] = subset
    return dict(n=len(e), prompts=len(first), clusters=len(set(group)),
                both={k: float(v.mean()) for k, v in by.items()}, P_minus=contrast, order=examined,
                M_one_flip=int((x ^ z).sum()), M_two_flip=int((x & z).sum()),
                M_joint_flip=int(flipped(correct("M")).sum()))


def passes(contrasts, paired_results):
    if not all(paired_results[k].get("clusters", 0) >= 2 for k in ("change", "keep")):
        return False
    return all(min(contrasts[k][v]["ci"][0] for v in ("mean", "all")) > 0 and
               paired_results["change"]["P_minus"][k]["ci"][0] > 0 and
               paired_results["keep"]["P_minus"][k]["pp"] >= -1e-10 for k in CONTROLS)


def analyze(p, y, clusters, links, previous, previous_pairs):
    n = len(y)
    stats = score(p, y, clusters)
    h = p["h"]
    marked = h != 0
    require(p["P"].shape == (n, 4) and np.isin(p["P"], [-1, 0, 1]).all()
            and np.array_equal(p["P"][~marked], p["H"][~marked]), "projection")
    u = sign(p["u"][marked])
    raw = u[:, 0]*u[:, 1]
    stats["slot"] = dict(same=int((raw > 0).sum()), opposite=int((raw < 0).sum()),
                         tied=int((raw == 0).sum()))
    hit = p["P"] == y[:, None]
    changed = (p["P"] != p["P"][:, :1]).any(1)
    stats["methods"]["P"] = dict(mean=float(hit.sum()/4), all=int(hit.all(1).sum()),
        cells=hit.sum(0).tolist(), low=2*n-int(marked.sum()), high=2*int(marked.sum()),
        unanswered=int((p["P"] == 0).sum()), unstable=int(changed.sum()),
        stable_wrong=int((~hit.any(1) & ~changed).sum()))
    draws = bootstrap(clusters)
    contrasts = {k: compare(hit, p[k] == y[:, None], *draws) for k in CONTROLS}
    paired_results = {k: pair_summary(links[k], p, y, clusters) for k in ("change", "keep")}
    for k in ("M", "H", "SA", "BBh"):
        r = stats["methods"][k]
        require([r["mean"], r["all"]] == previous["mean_all"][k], "MQ48 score")
    require(stats["diagnostics"]["color"]["changed_questions"] == previous["M"]["second_axis"]
            and stats["diagnostics"]["option"]["changed_questions"] == previous["M"]["first_axis"]
            and stats["methods"]["color"]["mean"] == previous["reviews"]["color"][0],
            "MQ48 instability")
    for k, r in paired_results.items():
        require(r["n"] == previous_pairs[k]["n"], "MQ48 pairs")
        if r["n"]:
            require(all(np.isclose(r["both"][a], previous_pairs[k]["both"][a], rtol=0, atol=1e-12)
                        for a in ("M", "H", "BBh")), "MQ48 pair score")
    stats.update(P_minus=contrasts, pairs=paired_results, P_pass=passes(contrasts, paired_results))
    return stats


def compact(s):
    def fmt(e):
        return [e.get("points", e.get("pp")), e["ci"]]
    def short(v):
        if not v["n"]:
            return v
        return dict(v, P_minus={k: fmt(a) for k, a in v["P_minus"].items()})
    return dict(n=s["n"], groups=s["groups"], candidates=s["candidates"],
        diagnostics=s["diagnostics"], slot=s["slot"], P_pass=s["P_pass"],
        methods={k: [v[t] for t in ("mean", "all", "unstable", "stable_wrong", "unanswered",
                                     "low", "high")] for k, v in s["methods"].items()},
        P_minus={k: [fmt(a["mean"]), fmt(a["all"])] for k, a in s["P_minus"].items()},
        pairs={k: short(v) for k, v in s["pairs"].items()})


def run(base, archive, prior, folder, out):
    validate(folder)
    public, idx, _, parts = plan(base)
    clusters = components(public, idx)
    old = load(Path(__file__).resolve().parents[1]/"reports/mq48_mirror/summary.json")
    out.mkdir()
    for kind in PINS:
        lower = kind == "lower"
        ids = (np.flatnonzero(np.isin(parts, LOWER)) if lower else
               np.array([r[0] for r in rows(base, archive, prior, "full")]))
        data = {}
        for name in SCENES[kind]:
            for key in MODELS:
                with np.load(folder/(name+"_"+key+".npz"), allow_pickle=False) as f:
                    require(set(f.files) == {*CONDITIONS, "grid", "u", "h", "P", "index"}
                            and np.array_equal(f["index"], ids), "population")
                    data[name, key] = {k: f[k] for k in f.files if k != "index"}
        truth = labels(idx, LOWER if lower else ("hand",))
        full = {}
        for part in ((*LOWER, "lower") if lower else ("hand",)):
            mask = parts[ids] == part if part != "lower" else np.ones(len(ids), bool)
            selected = ids[mask]
            y = truth[selected]
            links = pairs([public[j] for j in selected], [idx[j] for j in selected], y)
            for name in SCENES[kind]:
                case = name+"_"+part
                result = {}
                for key in MODELS:
                    p = {k: v[mask] for k, v in data[name, key].items()}
                    ref = old[kind]["items"]["/".join([part, key, name])]
                    previous = {k: old[kind]["pairs"]["/".join([case, key, k])]
                                for k in ("change", "keep")}
                    result[key] = analyze(p, y, clusters[selected], links, ref, previous)
                full[case] = dict(priority=decision(result)["priority"],
                                  passed=all(r["P_pass"] for r in result.values()), models=result)
                print(case, full[case]["priority"], full[case]["passed"])
        dump(out/(kind+"_full.json"), full)
        for case, item in full.items():
            item["models"] = {k: compact(v) for k, v in item["models"].items()}
        with (out/(kind+".json")).open("x") as f:
            f.write(json.dumps(full, allow_nan=False, sort_keys=True, separators=(",", ":"))+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("base", "archive", "prior", "folder", "out"):
        parser.add_argument(arg, type=Path)
    run(**vars(parser.parse_args()))
