"""Score locked MQ64 predictions against the two-pass teacher and 240 training answers.

python -B scripts/mq64_score.py BASE MQ61 ROOT
All comparisons use the same single-candidate and direct-answer fallbacks.
"""
import argparse
from pathlib import Path
import numpy as np
from mq8_data import dump
from mq16_fit import require
from mq61_score import array, effects, read
from mq62_score import PREVIOUS
import mq64_data
import mq64_learn
import mq64_route
from mq64_data import archive, check, digest, seal, SOURCE
from mq64_learn import KEYS, METHODS, HEADS, MODES
from mq64_route import masks


def rmse(v):
    return float(np.sqrt(np.mean(v**2)))


def validate(root, prior):
    archive(prior/"input", SOURCE)
    archive(prior/"fit", PREVIOUS)
    for folder, module, previous in (("data", mq64_data, None), ("plan", mq64_learn, "data"),
                                     ("predictions", mq64_route, "plan")):
        path = root/folder
        record = check(path, module)
        if previous:
            require(record[previous] == digest(root/previous/"seal.json"), "pipeline")
    for k in KEYS:
        for mode in MODES:
            name = k+"_"+mode+".npz"
            pred = array(root/"predictions"/name)
            require(set(pred) == set(masks(array(root/"plan"/name))) | {"F", "raw", "base"}
                    and all(v.shape == (240,) and np.isin(v, [-1, 0, 1]).all()
                            for v in pred.values()), "frozen decisions")


def compare(pred, y, query):
    rows = {}
    f = pred["F"]
    for k, x in pred.items():
        if k in query:
            cost = 214+int(query[k].sum())
        else:
            cost = {"F": 398, "raw": 480, "base": 398}[k]
        ok, good = x == y, f == y
        rows[k] = [int(ok.sum()), int(sum(x != f)), cost, int(sum(ok & ~good)),
                   int(sum(~ok & good)), int(sum(x == 0))]
    return rows


def evaluate(root, key, mode, data, y):
    name = key+"_"+mode+".npz"
    a = array(root/"plan"/name)
    pred = array(root/"predictions"/name)
    held = array(root/"data"/(key+"_held.npz"))["d"]
    reference = (held[:, 0]-held[:, 1])/2
    cal = array(root/"plan"/(key+"_cal.npz"))
    query = masks(a)
    rows = compare(pred, y, query)
    selected = {k: pred[k] for k in ("F", "Ponline", "raw", "base")}
    selected.update({k: pred[k+"46"] for k in METHODS})
    subset = data["state"] == 3
    gaps = effects(dict(G=selected["P"], **{"vs_"+k: v for k, v in selected.items() if k != "P"}),
                   y, data["cluster"], np.ones(len(y), bool))
    residual = {}
    for k in HEADS:
        err = a[k]-reference
        residual[k] = dict(target=rmse(err), calibration=rmse(cal[k]),
                           missing_response=2*rmse(err), mae=float(abs(err).mean()))
    mismatch = pred["P0"][subset] != pred["F"][subset]
    info = dict(expected=float(a["risk"].sum()), observed=int(mismatch.sum()),
                brier=float(np.mean((mismatch-a["risk"])**2)), retrieved={})
    for k in METHODS:
        q = query[k+"46"]
        bad = pred[k+"0"][subset] != pred["F"][subset]
        info["retrieved"][k] = int(sum(bad & q))
        require(sum(bad & ~q) == rows[k+"46"][1], "missed second pass")
    groups = {g: {k: int(sum(mask & (v == y))) for k, v in selected.items()} for g, mask in
              (("dual", subset), ("rare", data["h"] == 1), ("usual", data["h"] == -1))}
    return dict(rows=rows, gaps=gaps, residual=residual, risk=info, subgroups=groups)


def gate(record):
    main = record["hash"]
    a = main["rows"]
    e = main["residual"]
    return dict(strict=all(a["P46"][1] < a[k+"46"][1] for k in "RAGDZ"),
                controls=all(a["P46"][1] <= a[k+"46"][1] for k in "BSYH"),
                palettes=all(record[m]["rows"]["P46"][1] <= record[m]["rows"][k+"46"][1]
                             for m in ("red", "blue") for k in ("R", "G")),
                accuracy=a["P46"][0] >= max(a["R46"][0], a["G46"][0]),
                interval=main["gaps"]["vs_F"]["ci"][0] >= -2,
                error=e["P"]["target"] < min(e["B"]["target"], e["Y"]["target"]))


def run(base, prior, root):
    validate(root, prior)
    _, data, _, y = read(base, prior/"input", prior/"fit")
    results, checks = {}, {}
    for key in KEYS:
        result = {m: evaluate(root, key, m, data, y) for m in MODES}
        plans = [array(root/"plan"/(key+"_"+m+".npz")) for m in ("red", "blue")]
        held = array(root/"data"/(key+"_held.npz"))["d"]
        result["bias_gap"] = {k: rmse((held[:, 0]-plans[0][k])-(held[:, 1]+plans[1][k])) for k in HEADS}
        results[key] = result
        checks[key] = gate(result)
        t = result["hash"]
        print(key, {k: t["rows"][k][:3] for k in ("F", "P0", "P46", "Ponline", "R46", "G46", "A46")})
        print(key, t["gaps"]["vs_F"], checks[key])
    out = root/"score"
    out.mkdir()
    dump(out/"results.json", dict(models=results, checks=checks, advance=all(all(t.values()) for t in
         checks.values()), columns=["correct", "different_F", "inputs", "gain_F", "hurt_F", "unanswered"]))
    seal(out, __file__, predictions=digest(root/"predictions/seal.json"))
    print(out/"results.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("base", "prior", "root"):
        parser.add_argument(k, type=Path)
    run(**vars(parser.parse_args()))
