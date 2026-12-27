"""Score MQ69 after freezing predictions for both transfer cohorts.

python -B scripts/mq69_score.py BASE MQ61 ROOT
Includes source-only proxy checks, costs, paired comparisons and stopping rule.
"""
import argparse
from pathlib import Path
import numpy as np
import mq69_data
import mq69_agent
import mq69_replay
from mq8_data import digest, dump
from mq16_fit import require
from mq25_score import sign
from mq30_data import labels, LOWER, plan
from mq61_score import array
from mq64_data import archive, color
from mq69_agent import budgets, BUDGETED, SEEDS
from mq69_data import check, seal, TRAIN, KEYS
from mq69_replay import NAMES, MODES, COHORTS


def truth(base, prior, root):
    data = root/"data"
    check(data, mq69_data.__file__)
    s = check(root/"predictions", mq69_replay.__file__)
    require(s["fit"] == digest(root/"fit/seal.json") and s["inputs"] == digest(data/"seal.json")
            and s["agent"] == digest(Path(mq69_agent.__file__)), "prediction provenance")
    archive(prior/"input", TRAIN)
    t = array(prior/"input/train.npz")
    h = t["block"] == 1
    meta = array(data/"meta.npz")
    idx = plan(base)[1]
    y = (labels(idx, ("hand",))+labels(idx, LOWER))[meta["ids"]]
    require(np.isin(y, (-1, 1)).all(), "target answers")
    return t, {"held": (t["y"][h], t["noun"][h], t["ref"][h], None),
               "mirror": (y, meta["group"], None, meta["part"])}


def compare(d, y, group, names):
    cats, code = np.unique(group, return_inverse=True)
    n = len(cats)
    w = np.random.default_rng(SEEDS[0]).multinomial(n, np.full(n, 1/n), size=10000)
    size = w @ np.bincount(code)
    out = {}
    for arm in names:
        delta = (d["O"] == y).astype(int)-(d[arm] == y)
        z = (w @ np.bincount(code, weights=delta))/size
        out[arm] = dict(pp=100*float(delta.mean()), ci=(100*np.quantile(z, [.025, .975])).tolist(),
                        gained=int(sum(delta > 0)), hurt=int(sum(delta < 0)),
                        changes=int(sum(d["O"] != d[arm])))
    return out


def evidence(pred, y, h, ref, direct):
    path = ~direct
    identity = h == ref
    action = pred*h == y*ref
    return dict(both=int(sum(path & identity & action)), action_wrong=int(sum(path & identity & ~action)),
                identity_wrong=int(sum(path & ~identity & action)), cancelled=int(sum(
                    path & ~action & ~identity & (pred == y))),
                unresolved=int(sum(path & ~identity & ~action & (pred != y))),
                absent=int(sum(direct)), direct_right=int(sum(direct & (pred == y))))


def summarize(bank, d, info, primary):
    y, group, ref, part = info
    h = bank["h"]
    pair = h != 0
    masks = dict(all=np.ones(len(y), bool), pair=pair)
    if part is not None:
        masks.update({p: part == p for p in ("hand", "foot", "leg")})
        masks["lower"] = part != "hand"
    result = {}
    a, b = budgets(int(sum(pair)))
    for k in NAMES:
        pred, calls, direct = (d[k+s] for s in ("", "_calls", "_direct"))
        require(calls.shape == (len(y), 3) and np.isin(pred, (-1, 0, 1)).all()
                and not np.any(direct & ~calls[:, 2]), "trace")
        cost = int(calls.sum(0) @ [1, 1, 2])
        if k in BUDGETED or k.startswith("seed"):
            require(cost == int(sum(pair))+a+2*b+2*sum(~pair & (bank["single"] == 0)), "quota")
        base = d["F"]
        rec = {name: int(sum(mask & (pred == y))) for name, mask in masks.items()}
        rec.update(inputs=cost, reads=calls.sum(0).tolist(), unanswered=int(sum(pred == 0)),
                   checks=int(sum(calls[pair, 2])), direct_used=int(sum(direct & pair)),
                   revision_gain=int(sum(pair & direct & (pred == y) & (base != y))),
                   revision_hurt=int(sum(pair & direct & (pred != y) & (base == y))))
        if ref is not None:
            rec["paths"] = evidence(pred, y, h, ref, direct)
        result[k] = rec
    return dict(n=len(y), sizes={k: int(sum(v)) for k, v in masks.items()}, groups=len(set(group)),
                arms=result, gaps=compare(d, y, group, "RKJWYCLFADZ") if primary else {})


def gate(q):
    z = q["mirror"]["hash"]
    m = z["arms"]
    rec = dict(interval=all(z["gaps"][k]["ci"][0] > 0 for k in "RK"),
               controls=all(m["O"]["all"] >= m[k]["all"] for k in "JWYCLF"),
               body=all(m["O"][p] >= m["R"][p] for p in ("hand", "lower")))
    for tag, mode in (("mirror", "red"), ("mirror", "blue"), ("held", "hash")):
        r = q[tag][mode]["arms"]
        rec[mode if tag == "mirror" else "held"] = r["O"]["all"] >= r["R"]["all"]
    return rec


def run(base, prior, root):
    t, info = truth(base, prior, root)
    result = {}
    for key in KEYS:
        q = {}
        for tag in COHORTS:
            bank = array(root/"data"/(key+"_"+tag+".npz"))
            q[tag] = {}
            for mode in MODES:
                d = array(root/"predictions"/(key+"_"+tag+"_"+mode+".npz"))
                z = summarize(bank, d, info[tag], mode == "hash")
                q[tag][mode] = z
                print(key, tag, mode, {k: v["all"] for k, v in z["arms"].items()})
        v = color(t[key])
        pred = sign((v[:, 0]-v[:, 1])/2)*t["h"]
        q["proxy_198"] = evidence(pred, t["y"], t["h"], t["ref"], np.zeros(len(pred), bool))
        q["checks"] = gate(q)
        result[key] = q
        print(key, q["checks"], q["proxy_198"])
    out = root/"score"
    out.mkdir()
    dump(out/"results.json", dict(models=result, advance=all(all(q["checks"].values()) for q in result.values())))
    seal(out, __file__, predictions=digest(root/"predictions/seal.json"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("base", "prior", "root"):
        cli.add_argument(k, type=Path)
    run(**vars(cli.parse_args()))
