"""Verify both MQ152 seals, replay the old decisions, then score all arms.

python -B scripts/mq152_score.py RUNS INPUTS PIN CONTROLS HASH GPU HASH OUTPUT
Local detailed JSON contains aggregate training-side evidence, no raw predictions.
"""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from mq8_data import digest, dump
from mq72_agent import parse
from mq77_inputs import load, seal, MODELS
from mq77_policy import require
import mq151_data as data
import mq151_rank as rank
import mq151_stats as stats
import mq152_controls as controls
import mq152_inputs as inputs


def predictions(panels, pin, linear, lin_sha, gpu, gpu_sha):
    c = seal(linear, lin_sha)
    require(c["inputs"] == pin and c["code"] == digest(Path(controls.__file__))
            and c["rank"] == digest(Path(rank.__file__)), "control code")
    meta = seal(gpu, gpu_sha)
    cfg = load(gpu/"config.json", meta["model"])
    require(cfg["inputs"] == pin and cfg["seeds"] == [20261230, 20261231, 20270101]
            and cfg["steps"] == 64, "gpu plan")
    for k, val in cfg["code"].items():
        parent = inputs.PLAN.parent if k.endswith(".md") else Path(__file__).parent
        require(digest(parent/k) == val, "pilot version")
    arms = {p: data.array(linear/(p+".npz")) for p in panels}
    count = 0
    params = {}
    for arch in ("MLP", "Set"):
        collected = {k: [] for k in panels}
        for seed in cfg["seeds"]:
            name = arch+"_"+str(seed)
            d = seal(gpu/name, meta["files"][name+"/seal.json"])
            require(d["model"] == meta["model"] and len(d["files"]) == 1
                    and len(d["heads"]) == 9, "head count")
            for key, row in d["heads"].items():
                require(row["loss"][-1][0] == cfg["steps"], "steps")
                typ = key.rsplit("_", 1)[0].replace("_"+str(seed), "")
                require(params.setdefault(typ, row["params"]) == row["params"], "dimensions")
                count += 1
            raw = data.array(gpu/name/next(iter(d["files"])))
            for p, z in panels.items():
                a = raw[p]
                ok = z["mask"] if p != "mirror" else np.ones((len(z["ids"]), 3), bool)
                require(a.shape == ok.shape and np.isfinite(a[ok]).all()
                        and np.isneginf(a[~ok]).all(), "score values")
                collected[p].append(a.astype(float))
                arms[p][name] = a > 0 if p == "mirror" else controls.choose(a, ok)
        for p, trials in collected.items():
            a = np.mean(trials, axis=0)
            arms[p][arch+"_mean"] = a > 0 if p == "mirror" else controls.choose(a, panels[p]["mask"])
    return arms, dict(config=cfg, fits=count, params=params, seconds=meta["seconds"],
                      peak_bytes=meta["peak_bytes"])


def comparisons(choices, groups, ref):
    result = {}
    for k, a in choices.items():
        base = [ref] if k != ref else []
        if ref == "A" and k != "J":
            base.append("J")
        if k.startswith("Set_"):
            base.append(k.replace("Set_", "MLP_"))
        result[k] = {b: stats.contrast(a, choices[b], groups) for b in base}
    return result


def describe(z):
    x = z["x"][:, 0]
    a = (x[:, 0], np.exp(x[:, 12]+x[:, 13]), x[:, 8], 1-x[:, 3])
    return {key: dict(mean=round(float(v.mean()), 6), q25_50_75=np.round(
        np.percentile(v, (25, 50, 75)), 6).tolist())
            for key, v in zip(("confidence", "area_ratio", "hand_covered", "vote_mismatch"), a)}


def attribution(z, idx, hits, weights):
    ids = z["ids"]
    diff = z["moves"][np.arange(len(ids)), idx] != z["moves"][:, 0]
    box, hand = diff.T
    fields = dict(det=[0, 1, 2], prior=[3, 4, 5], gap=[6, 7, 14, 15],
                  overlap=[8, 9, 16, 17], center=list(controls.CENTER), scale=list(controls.SCALE))
    keys = ["A", "box", "hand", "J"]
    perf = np.column_stack([hits[k][:, 2] for k in keys]).astype(int)

    def totals(a):
        v = a.sum(0)
        d = a[:, -1]-a[:, 0]
        return dict(n=len(a), cells=v.tolist(), interaction=int(v[3]-v[2]-v[1]+v[0]),
                    gain=int(sum(d > 0)), harm=int(sum(d < 0)))

    out = dict(full=totals(perf), eligible=totals(perf[ids]), features=describe(z))
    for k, ok in (("both", box & hand), ("box", box & ~hand), ("hand", hand & ~box)):
        out[k] = totals(perf[ids[ok]])
    counts = {k: Counter() for k in ("gain", "harm", "tie")}
    for i in np.flatnonzero(hand & ~box):
        w = weights[str(z["fold"][i]) if "fold" in z else "final"]["heads"]["J"]
        a = z["x"][i]
        values = (a[idx[i]]-a[0])*w
        v = {k: values[g].sum() for k, g in fields.items()}
        require(np.isclose(sum(v.values()), (a[idx[i]]-a[0])@w) and sum(v.values()) >= -1e-9,
                "historical margin")
        delta = perf[ids[i], -1]-perf[ids[i], 0]
        counts[{0: "tie", 1: "gain", -1: "harm"}[delta]][max(v, key=v.get)] += 1
    out["dominant_hand_only"] = counts
    return out


def actions(z, pred, rows, old):
    ids = z["ids"]
    data.same(ids, [i for i, x in enumerate(rows) if rank.available(x)])
    data.same(z["moves"][:, 0], [rows[i]["base"] for i in ids])
    n = np.arange(len(ids))
    moves = dict(A=[r["base"] for r in rows])
    for k, index in pred.items():
        require(index.shape == ids.shape and (index >= 0).all() and z["mask"][n, index].all(),
                "illegal action")
        moves[k] = moves["A"].copy()
        for i, v in zip(ids, z["moves"][n, index].tolist(), strict=True):
            moves[k][i] = v
    for key in ("A", "J"):
        require(moves[key] == [r[key] for r in old], "old decisions")
    moves["box"] = [[b[0], a[1]] for a, b in zip(moves["A"], moves["J"])]
    moves["hand"] = [[a[0], b[1]] for a, b in zip(moves["A"], moves["J"])]
    return moves


def evaluate(rows, refs, moves, m):
    n = len(refs)
    acc = {}
    for k, actions_for_arm in moves.items():
        a = np.zeros((n, 3), bool)
        for i, (act, row) in enumerate(zip(actions_for_arm, rows, strict=True)):
            a[i] = stats.hit(refs[i], act, row.get("fallback", [0])[m])
        acc[k] = a
    return acc


def panel(acc, refs, clean=False, pairs=None):
    mask = np.array([not clean or r["clean"] for r in refs])
    groups = np.array([r["group"] for r in refs])
    hit = {k: a[mask, 2] for k, a in acc.items()}
    out = dict(n=int(mask.sum()), groups=len(set(groups[mask])),
               counts={k: a[mask].sum(0).tolist() for k, a in acc.items()},
               comparisons=comparisons(hit, groups[mask], "A"))
    if pairs is not None:
        a, b = np.asarray(pairs).T
        require((groups[a] == groups[b]).all() and sorted(np.r_[a, b]) == list(range(len(refs))),
                "pairing")
        both = {k: h[a] & h[b] for k, h in hit.items()}
        out["paired"] = dict(n=len(a), counts={k: int(v.sum()) for k, v in both.items()},
                             comparisons=comparisons(both, groups[a], "A"))
    return out


def mirror(root, prior, panel_data, pred):
    z = data.array(prior/"inputs/mirror.npz")
    y, fold = data.mirror_truth(root, z)
    ids = panel_data["ids"]
    data.same(panel_data["fold"], fold[ids])
    data.same(pred["spacing"], data.array(prior/"fit/switch.npz")["learned"][ids])
    public = data.plan(data.run(root, "16_body"))[0]
    kinds = np.array([parse(public[i]["question"]) for i in z["ids"]])
    data.same(kinds[ids], np.array(inputs.CODES)[panel_data["codes"]])
    allow = np.isin(np.arange(len(y)), ids)
    require(len(y) == 609 and allow.sum() == 223 and (kinds == "object").sum() == 178
            and sum(allow & (kinds == "object")) == 132 and rank.budget(z, "D")[ids].all(), "population")
    base = z["Full"] == y[:, None]
    other = z["D"] == y[:, None]
    data.same(panel_data["delta"], other[ids].astype(int)-base[ids].astype(int))
    scores = dict(Full=base)
    changes = {}
    for key, switch in pred.items():
        require(switch.dtype == bool and switch.shape == (len(ids), 3), "invalid switch")
        scores[key] = base.copy()
        scores[key][ids] = np.where(switch, other[ids], base[ids])
        changes[key] = switch.sum(0).tolist()

    def summary(mask, ci=False):
        counts = {}
        for k, v in scores.items():
            a = v[mask]
            b = base[mask]
            counts[k] = dict(hit=a.sum(0).tolist(), gain=(a & ~b).sum(0).tolist(),
                             harm=(b & ~a).sum(0).tolist())
        r = dict(n=int(mask.sum()), eligible=int(sum(mask & allow)), counts=counts)
        if ci:
            r["contrasts"] = [comparisons({k: v[mask, m] for k, v in scores.items()},
                                          z["group"][mask], "Full") for m in range(3)]
        return r

    obj = kinds == "object"
    return dict(changes=changes, all=summary(np.ones(len(y), bool), True),
                eligible_object=summary(obj & allow, True), object=summary(obj, True),
                types={str(t): summary(kinds == t) for t in sorted(set(kinds))},
                parts={str(t): summary(z["part"] == t) for t in sorted(set(z["part"]))})


def main(root, inp, pin, linear, lin_sha, gpu, gpu_sha, out):
    require(not out.exists(), "new output required")
    panels = inputs.checked(inp, pin)
    arms, summary = predictions(panels, pin, linear, lin_sha, gpu, gpu_sha)
    print("Verified prediction seals", summary["fits"], summary["params"])
    prior = inputs.previous(root)
    items = load(prior/"inputs/inputs.json")
    old = load(prior/"fit/answers.json")
    heads = load(prior/"fit/heads.json")["visor"]
    for key, v in load(linear/"heads.json")["binding"]["J"].items():
        np.testing.assert_allclose(v, heads[key]["heads"]["J"], atol=1e-7, rtol=1e-7)
    decisions = {k: actions(panels[k], arms[k], items[k], old[k]) for k in inputs.PANELS}
    refs, pairs = data.visor_truth(root, items["visor"])
    truth = data.hico_truth(root, {p: items[p] for p in inputs.PANELS[1:]})
    truth["visor"] = refs
    result = dict(controls=lin_sha, gpu=gpu_sha, pilot=summary, bootstrap_seed=stats.SEED,
                  score=digest(Path(__file__)), attribution={})
    for k in inputs.PANELS:
        result[k] = {}
        for m, model in enumerate(("PT",) if k == "visor" else MODELS):
            acc = evaluate(items[k], truth[k], decisions[k], m)
            result[k][model] = panel(acc, truth[k], pairs=pairs if k == "visor" else None)
            if k != "visor":
                result[k][model+"_clean"] = panel(acc, truth[k], clean=True)
            if not m:
                result["attribution"][k] = attribution(panels[k], arms[k]["J"], acc, heads)
            print(k, model, {t: int(v[:, 2].sum()) for t, v in acc.items()})
    result["mirror"] = mirror(root, prior, panels["mirror"], arms["mirror"])
    mm = result["mirror"]["all"]["counts"]
    print("MirrorQA", {k: v["hit"] for k, v in mm.items()})
    v = result["visor"]["PT"]
    require(v["counts"]["A"][2] == 261 and v["counts"]["J"][2] == 286
            and v["paired"]["counts"]["J"] == 70 and mm["Full"]["hit"] == [483, 488, 476]
            and mm["spacing"]["hit"] == [479, 489, 480], "old scores")
    require([result["transfer"][key]["counts"]["J"][2] for key in MODELS] == [143, 144],
            "old HICO scores")
    dump(out, result)
    print("Aggregates", digest(out))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("root", "inp", "pin", "linear", "lin_sha", "gpu", "gpu_sha", "out"):
        parser.add_argument(field, type=str if field in ("pin", "lin_sha", "gpu_sha") else Path)
    main(**vars(parser.parse_args()))
