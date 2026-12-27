"""Score already sealed MQ83 predictions against old training answers.

python -B scripts/mq83_score.py MQ16 MQ58 MQ60 MQ61 BLIND RESULTS_JSON
"""
import argparse
from pathlib import Path

import numpy as np
from mq8_data import digest, dump
from mq61_score import array, read
from mq77_inputs import MODELS, SEALS, binary, load, seal
from mq77_policy import require
from mq77_factor import compare
import mq83_mapping
import mq83_predict
from mq83_null import reference
from mq83_predict import PLAN, PROTOCOL, PANELS, PRIOR

FIT = "a59d2830abc17a9a393dc827fab1cdc051c4734598eabe1bdd9e11ebcba6b47f"
BLIND = "947cbfb4640ef63ee05d81dd965feec6164dd8da8bf10564233886a5e84ab31c"


def targets(base, mid, last, old, blind):
    seal(mid/"score", SEALS[1])
    seal(last/"score", SEALS[2])
    seal(old/"input", PRIOR)
    seal(old/"fit", FIT)
    _, _, _, mirror = read(base, old/"input", old/"fit")
    transfer = load(last/"score/records.json")
    gold = {"mirror": mirror}
    for key in MODELS:
        first = load(mid/"score"/(key+".json"))
        d = array(blind/f"source_{key}.npz")
        state = array(blind/"source.npz")["state"]
        np.testing.assert_array_equal(binary([r["D"]["answer"] for r in first]), d["direct"])
        np.testing.assert_array_equal(binary([r["R"]["answer"] for r in first]),
                                      np.where(state == 3, d["hand"], d["direct"]))
        for panel, y in (("source", binary([r["truth"] for r in first])),
                         ("transfer", binary([r["y"] for r in transfer[key]]))):
            np.testing.assert_array_equal(gold.setdefault(panel, y), y)
        d = array(blind/f"transfer_{key}.npz")
        for name, prev in (("hand", "A"), ("direct", "D")):
            np.testing.assert_array_equal(d[name], binary([r["pred"][prev] for r in transfer[key]]))
        f = array(old/"fit"/(key+"_target.npz"))
        d = array(blind/f"mirror_{key}.npz")
        for name, prev in (("hand", "F"), ("direct", "D"), ("quality", "P")):
            np.testing.assert_array_equal(d[name], f[prev])
    return gold


def contrast(a, b, group):
    effects = compare(a, b, group)
    return {k.replace("noun", "group"): v for k, v in effects.items()}


def evaluate(meta, pred, y):
    action = pred["action"]
    h, group, block = (meta[k] for k in ("hand", "group", "block"))
    pair, single = meta["state"] == 3, abs(meta["state"]) == 1
    require(np.isin(y, [-1, 1]).all() and pair.shape == y.shape, "labels")
    require(np.array_equal(pred["hand"][pair], (action*h)[pair]), "decoder")
    others = ~(pair | single)
    for name, z in pred.items():
        if name not in ("action", "direct"):
            np.testing.assert_array_equal(z[single], meta["state"][single])
            np.testing.assert_array_equal(z[others], pred["direct"][others])
    hit = {name: z == y for name, z in pred.items() if name != "action"}
    def cells(mask):
        wins = {}
        for name, good in hit.items():
            wins[name] = int(good[mask].sum())
        return dict(n=int(mask.sum()), groups=len(set(group[mask])), correct=wins)
    def changes(mask, name):
        x, z = hit["hand"][mask], hit[name][mask]
        gain, harm = int(sum(x & ~z)), int(sum(~x & z))
        return dict(gain=gain, harm=harm, net=gain-harm)
    metrics = {name: contrast(hit["hand"], other, group)
               for name, other in hit.items() if name != "hand"}
    parts = {}
    for name, mask in dict(pair=pair, single=single, fallback=others, rare=h == 1, usual=h == -1).items():
        parts[name] = dict(**cells(mask), vs_direct=changes(mask, "direct"),
                           vs_common=changes(mask, "common"))
    require(metrics["common"]["net"] == parts["rare"]["vs_common"]["net"], "minority effect")
    support = {k: pair & (meta[k] != 0) for k in ("shoulder", "elbow", "wrist")}
    support["joint"] = np.logical_and.reduce(list(support.values()))
    fixed = int(hit["hand"][~pair].sum())
    def permute(labels):
        return reference(h[pair], action[pair], y[pair], labels[pair], fixed)
    blocked, pooled = permute(block), permute(np.zeros(len(y), int))
    return dict(full=cells(np.ones(len(y), bool)), contrasts=metrics, parts=parts,
                ties={name: int(sum(pred[name] == 0)) for name in hit},
                support={k: cells(z) for k, z in support.items()}, blocked=blocked, pooled=pooled)


def criteria(result):
    def check(d):
        t = d["contrasts"]
        common = t["common"]["ci"][0] > 0 and t["reverse"]["net"] > 0
        joint = d["support"]["joint"]["correct"]
        geometry = all(t[k]["net"] > 0 and joint["hand"] > joint[k] for k in ("shoulder", "elbow"))
        x = d["blocked"]
        available = x["mixed"] >= 10 and x["expected_changes"] >= 10
        return dict(per_image=common, geometry=geometry, sufficient=available,
                    blocked=available and x["observed"] > x["interval"][1])
    flags = [check(d) for d in result.values()]
    return {k: all(f[k] for f in flags) for k in flags[0]}


def run(base, mid, last, old, blind, out):
    info = seal(blind, BLIND)
    require(info["plan"] == digest(PROTOCOL) == PLAN
            and info["method"] == digest(Path(mq83_mapping.__file__))
            and info["reader"] == digest(Path(mq83_predict.__file__)), "frozen code")
    gold = targets(base, mid, last, old, blind)
    results, passes = {}, {}
    for panel in PANELS:
        meta = array(blind/f"{panel}.npz")
        z = {k: evaluate(meta, array(blind/f"{panel}_{k}.npz"), gold[panel]) for k in MODELS}
        results[panel] = z
        passes[panel] = criteria(z)
        print(panel, passes[panel])
        for key, d in z.items():
            print(key, d["full"], d["contrasts"]["common"]["ci"])
            print("blocked", d["blocked"])
    passes["primary"] = {k: passes["transfer"][k] and passes["mirror"][k] for k in passes["mirror"]}
    dump(out, dict(plan=PLAN, blind=BLIND, versions=info["versions"], routing=info["panels"],
                   panels=results, criteria=passes))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs=6)
    run(*parser.parse_args().paths)
