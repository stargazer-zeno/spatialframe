"""Evaluate paired MirrorQA training outputs from MQ43 after full blind capture.

python -B scripts/mq46_switch.py MQ16 MQ8 MQ30_FIT MQ43_DECISIONS NEW
For new full data append --target CAPTURE Q4 Q8 and either --lower MQ31 MQ32
or --prior MQ37. Writes private edge lists and a public aggregate summary.
"""
import argparse
from pathlib import Path
import numpy as np

from mq8_data import digest, checked, dump
from mq16_fit import require, load
from mq25_score import sign
from mq30_data import plan, components, labels, LOWER
from mq34_joint import METHODS, MODELS, frozen, apply, reconstruct, FIT
from mq43_decide import observations, lower_jobs, hands, hand_binding, binding
from mq43_score import validate_seal, read
from mq46_pairs import study, gate

HISTORY = "5af43ed543af7f7f794f038515a73396564140dd7524260ff1113aed413058c3"
SCENES = {"history": ("original",), "hand": ("original", "recover"), "lower": ("frame", "question")}


def inputs(folder, base, archive, public, idx, target, lower, prior):
    kind = validate_seal(folder)
    if kind == "history":
        require(not any((target, lower, prior)) and digest(folder/"seal.json") == HISTORY, "history")
        return kind, None
    require(target and len(target) == 3, "missing full capture")
    capture, *outputs = target
    if kind == "lower":
        require(lower and not prior, "lower manifests")
        mode, jobs = lower_jobs(*lower, capture, public, idx)
        details = checked(capture, "diagnostics.jsonl", "seal.json")
    else:
        require(prior and not lower, "missing hand manifest")
        mode, jobs, details = hands(base, archive, prior, capture)
    require(mode == "full", "no smoke scoring")
    seals = {"capture": digest(capture/"seal.json")}
    data = {}
    for key, output in zip(MODELS, outputs):
        expect = (binding if kind == "lower" else hand_binding)(key, archive, capture, mode)
        data[key], seals[key] = observations(kind, mode, jobs, details, expect, output)
    require(seals == load(folder/"seal.json")["inputs"], "capture changed")
    return kind, (np.array([job[0] for job in jobs]), data)


def prepare(fit, folder, archive, public, idx, folds, parts, kind, observed):
    lower = np.flatnonzero(np.isin(parts, LOWER))
    data = {k: frozen(fit, k) for k in MODELS}
    ref = data["q4"][0]
    ids = lower if kind == "lower" else ref["index"][ref["marked"]]
    require(len(ids) == (369 if kind == "lower" else 240) and
            (observed is None or np.array_equal(observed[0], ids)), "wrong input order")
    saved = read(folder, kind, ids)
    scenarios = {name: {} for name in SCENES[kind]}
    if kind == "history":
        scenarios["lower_baseline"] = {}
    for key, (d, weights) in data.items():
        require(np.array_equal(d["index"], ref["index"]) and
                np.array_equal(d["marked"], ref["marked"]), "different fit ids")
        obs = observed[1][key] if observed else dict(original=reconstruct(archive, key, public, idx, ids))
        for name in SCENES[kind]:
            a, u, h = obs[name]
            out = apply(d, weights, ids, folds, a, u, h)
            require(all(np.array_equal(out[k], saved[key][name][k]) for k in (*METHODS, "h")),
                    "decision replay mismatch")
            s = d["H"][np.searchsorted(d["index"], ids)]
            w = np.stack([weights[f"fold{k}_M"] for k in range(4)])[folds[ids]]
            require(w.shape == (len(ids), 4, 3), "joint head")
            scenarios[name][key] = (ids, {k: out[k] for k in METHODS},
                                    dict(s=s, u=u, h=h, w=w, M=out["M"]))
        if kind == "history":
            rows = np.searchsorted(d["index"], lower)
            require(np.array_equal(d["index"][rows], lower), "baseline alignment")
            with np.load(fit/(key+".npz"), allow_pickle=False) as f:
                pred = {k: np.repeat(sign(f[k][rows].mean(1, keepdims=True)), 4, axis=1)
                        for k in ("H", "native")}
            scenarios["lower_baseline"][key] = (lower, pred, None)
    return scenarios


def run(base, archive, fit, folder, out, target=None, lower=None, prior=None):
    require(__debug__, "checks required")
    public, idx, folds, parts = plan(base)
    kind, raw = inputs(folder, base, archive, public, idx, target, lower, prior)
    scenarios = prepare(fit, folder, archive, public, idx, folds, parts, kind, raw)
    out.mkdir()
    binding_info = dict(kind=kind, decisions=digest(folder/"seal.json"), fit=FIT,
                        scripts={p.name: digest(p) for p in Path(__file__).parent.glob("mq46_*.py")})
    dump(out/"binding.json", binding_info)
    clusters = components(public, idx)
    all_results, passed, links = {}, {}, {}
    for name, models in scenarios.items():
        is_lower = name == "lower_baseline" or kind == "lower"
        gold = labels(idx, LOWER if is_lower else ("hand",))
        for part in ((*LOWER, "lower") if is_lower else ("hand",)):
            tag = name+"_"+part
            results = {}
            for key, (ids, pred, factors) in models.items():
                mask = parts[ids] == part if part != "lower" else np.isin(parts[ids], LOWER)
                use = ids[mask]
                require(len(use) == {"foot": 245, "leg": 124, "lower": 369, "hand": 240}[part], "rows")
                results[key], edges = study([public[i] for i in use], [idx[i] for i in use],
                    gold[use], clusters[use], folds[use], {k: v[mask] for k, v in pred.items()},
                    {k: v[mask] for k, v in factors.items()} if factors else None)
                for k, v in edges.items():
                    positions = use[v[:, :2]]
                    require(np.array_equal(links.setdefault(part+"_"+k, positions), positions),
                            "pair membership")
            all_results[tag] = results
            passed[tag] = None if name == "lower_baseline" else gate(results)
            print(tag, {k: v["n"] for k, v in results["q4"].items() if isinstance(v, dict)}, passed[tag])
    np.savez(out/"pairs.npz", **links)
    dump(out/"summary.json", dict(kind=kind, results=all_results, passed=passed, subject_verified=False))
    dump(out/"seal.json", {p.name: digest(p) for p in out.iterdir()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("base", "archive", "fit", "folder", "out"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--target", nargs=3, type=Path)
    parser.add_argument("--lower", nargs=2, type=Path)
    parser.add_argument("--prior", type=Path)
    run(**vars(parser.parse_args()))
