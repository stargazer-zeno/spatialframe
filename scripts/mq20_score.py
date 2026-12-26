"""Evaluate sealed nested question calibration on the MQ16 training split.

Usage: python -B scripts/mq20_score.py MQ16 MQ19 FIT NEW.json.
Only aggregate statistics, cost and provenance leave the private run.
"""
import argparse
from pathlib import Path

import numpy as np

from mq8_data import digest, dump
from mq16_features import MODES, REVISIONS, SEED
from mq16_fit import load, require, verify
from mq16_score import pairs, arm, Cluster, DRAWS
from mq19_pairs import groups_for, count
from mq19_score import validate as previous
from mq20_fit import FOLDS, METHODS, N_NULL, apply, centers, keys_for, project


def validate(base, folder):
    seal = load(folder/"seal.json")
    require(seal["plan"] == digest(base/"plan/seal.json") and seal["seed"] == SEED
            and seal["code"] == digest(Path(__file__).with_name("mq20_fit.py"))
            and seal["draws"] == N_NULL, "fit changed")
    expected = {f"{model}.{role}.npz" for model in REVISIONS for role in ("parameters","predictions")}
    require(set(seal["files"]) == expected, "missing file")
    for m in REVISIONS:
        require(seal["sources"][m] == digest(base/m/"seal.json"), "input drift")
    for name,sha in seal["files"].items():
        require(digest(folder/name) == sha, "archive altered")
    return seal


def read(folder, model, h, info, canon, parts, folds):
    with np.load(folder/f"{model}.predictions.npz",allow_pickle=False) as z:
        data = dict(z)
    require(set(data) == set(METHODS) | {"z","null","image","uncached"}, "wrong methods")
    x = tuple(h[MODES.index(m),:,-1].astype(float) for m in ("native","swap","text"))
    with np.load(folder/f"{model}.parameters.npz",allow_pickle=False) as params:
        for k in FOLDS:
            ids = np.flatnonzero(folds == k)
            head = params["train_"+"".join(str(j) for j in FOLDS if j != k)]
            pred, zs, delta, raw = project(head,x,canon,ids)
            adjusted = apply(info[k],params[f"null_{k}"],parts[ids],zs,delta,raw)
            for key,arr in dict(image=pred,**adjusted).items():
                output = data[key][:,ids] if key == "null" else data[key][ids]
                require(np.allclose(arr,output,rtol=0,atol=1e-9), "replay error")
    return data


def error_diff(cluster, before, after):
    d = np.square(before) - np.square(after)
    draws = cluster.w @ np.bincount(cluster.idx,weights=d) / cluster.ns
    return dict(reduction=float(d.mean()), ci=np.percentile(draws,[2.5,97.5]).tolist())


def distribution(sample):
    q = np.percentile(sample,[5,50,95])
    return dict(p05=float(q[0]), median=float(q[1]), p95=float(q[2]),
                mean=float(sample.mean()))


def invariants(image, offset, canon, ix):
    require(np.array_equal(offset, offset[canon]), "offset not shared")
    adjusted = image - offset[:,None]
    base_gap = image[ix[:,1]] - image[ix[:,0]]
    gap = adjusted[ix[:,1]] - adjusted[ix[:,0]]
    require(np.allclose(gap,base_gap,rtol=0,atol=1e-12)
            and np.array_equal(gap>0,base_gap>0), "changed ranking")
    require(np.allclose(np.diff(adjusted),np.diff(image),rtol=0,atol=1e-12),
            "changed order effect")

    def separable(score):
        return score[ix[:,1]].min(1) > score[ix[:,0]].max(1)

    require(np.array_equal(separable(image), separable(adjusted)), "changed separability")
    return adjusted


def summary(score, y, ix, parts):
    ok = (score*y[:,None]>0).all(1)
    paired = ok[ix].all(1)
    grouped = {}
    for name,use in groups_for(parts):
        sel = use[ix[:,0]]
        grouped[name] = dict(n=count(use), dual=count(ok[use]), n_pairs=count(sel),
                             four=count(paired[sel]))
    return dict(groups=grouped,original=arm(np.sign(score[:,0]),y,ix),
                swap=arm(np.sign(score[:,1]),y,ix)), ok, paired


def decision(stats, diffs, null):
    primary = stats["question"]
    main = primary["groups"]
    base = stats["base"]["groups"]
    controls = ("part","constant","subtract","unbalanced")
    mechanism = dict(below_constant=primary["mse"] < stats["constant"]["mse"],
                     below_part=primary["mse"] < stats["part"]["mse"],
                     positive_interval=diffs["constant"]["error"]["ci"][0] > 0,
                     below_null=primary["mse"] < null["mse"]["p05"])
    performance = dict(gain=diffs["base"]["four"]["delta_pp"] >= 3,
                       interval=diffs["base"]["four"]["ci_pp"][0] > 0,
                       beats_controls=all(main["all"]["four"] > stats[k]["groups"]["all"]["four"]
                                          for k in controls),
                       beats_null=main["all"]["four"] > null["four"]["p95"],
                       no_limb_loss=main["limbs"]["four"] >= base["limbs"]["four"],
                       no_hand_loss=main["hand"]["four"] >= base["hand"]["four"],
                       no_total_loss=main["all"]["dual"] >= base["all"]["dual"])
    return dict(mechanism=mechanism, performance=performance,
                passes=all(mechanism.values()) and all(performance.values()))


def assess(data, rows, canon, y, parts, ix, clusters):
    full, paired, prompt = clusters
    image = data["image"]
    reps, center = centers(image.mean(1),canon,y)
    require(len(reps)==55 and len(ix)==175, "wrong prompts")
    results, errors, dual, four = {}, {}, {}, {}
    for name in METHODS:
        adjusted = invariants(image,data[name],canon,ix)
        report, dual[name], four[name] = summary(adjusted,y,ix,parts)
        errors[name] = center - data[name][reps]
        report["mse"] = float(np.mean(errors[name]**2))
        report["mae"] = float(np.mean(np.abs(errors[name])))
        results[name] = report
    compare = {}
    for key in METHODS:
        if key != "question":
            compare[key] = dict(error=error_diff(prompt,errors[key],errors["question"]),
                                four=paired.diff(four["question"],four[key]),
                                dual=full.diff(dual["question"],dual[key]))
    shuffled = data["null"]
    require(shuffled.shape == (N_NULL,len(rows)) and np.array_equal(shuffled[:,canon],shuffled),
            "permutation shape or identity")
    null_mse = ((center - shuffled[:,reps])**2).mean(1)
    null_ok = ((image[None,:,:] - shuffled[:,:,None])*y[None,:,None] > 0).all(2)
    null_hits = null_ok[:,ix].all(2).sum(1)
    null = dict(mse=distribution(null_mse), four=distribution(null_hits),
                dual=distribution(null_ok.sum(1)),
                mse_better_or_tie=count(null_mse <= results["question"]["mse"]),
                four_better_or_tie=count(null_hits >= four["question"].sum()))
    primary = image - data["question"][:,None]
    uncached = image - data["uncached"][:,None]
    raw = summary(uncached,y,ix,parts)[0]
    stability = dict(changed=count(np.sign(primary) != np.sign(uncached)),
                     unshared=raw["groups"]["all"],
                     max_shift=float(abs(primary - uncached).max()))
    return dict(arms=results, question_vs=compare, null=null, batch_check=stability,
                checks=decision(results,compare,null))


def score(base, mq19, folder):
    seal = validate(base, folder)
    prev = previous(mq19/"fit", base)
    require(seal["sources"]==prev["sources"], "MQ19 features changed")
    rows, idx, y, folds, archives, _ = verify(base)
    canon = keys_for(rows)
    parts = np.array([r["part"] for r in idx])
    ix = pairs(rows,y)
    reps, _ = centers(y,canon,y)
    q = np.array([r["question"] for r in rows])
    clusters = Cluster(q), Cluster(q[ix[:,0]]), Cluster(q[reps])
    out = dict(seed=SEED, draws=DRAWS, shuffles=N_NULL, n=len(rows),
               prompts=len(np.unique(canon)), eligible=len(reps), pairs=len(ix), models={},
               code=digest(Path(__file__)), fit=seal["code"], sources=seal["sources"])
    for model, (h, _, _, _, costs) in archives.items():
        info = seal["summaries"][model]
        data = read(folder, model, h, info, canon, parts, folds)
        with np.load(mq19/"fit"/f"{model}.scores.npz",allow_pickle=False) as before:
            require(np.allclose(before["dual"],data["image"],rtol=0,atol=1e-8),
                    "MQ19 did not replay")
        item = assess(data, rows, canon, y, parts, ix, clusters)
        item["folds"] = info
        item["cost"] = {k:costs[k] for k in ("native","text","swap")}
        out["models"][model] = item
    out["gate"] = all(t["checks"]["passes"] for t in out["models"].values())
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base","mq19","fit","out"):
        parser.add_argument(name,type=Path)
    p = parser.parse_args()
    result = score(p.base,p.mq19,p.fit)
    dump(p.out,result)
    print(p.out, "gate", result["gate"])
    for model, value in result["models"].items():
        print(model, {k:(round(a["mse"],6),a["groups"]["all"]["four"])
                      for k,a in value["arms"].items()})
