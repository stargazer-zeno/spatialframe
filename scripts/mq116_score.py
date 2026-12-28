"""Score only the sealed MirrorQA training decisions and return joint aggregates.

python -B scripts/mq116_score.py MQ16 BLIND PIN NEW_JSON
"""
import argparse
from pathlib import Path

import numpy as np

from mq8_data import dump, digest
from mq61_score import array
from mq77_inputs import load, seal, MODELS
from mq77_policy import require
from mq101_audit import paired, SEED, REPS
from mq113_score import truth
from mq116_inputs import PLAN, ARMS
import mq116_decode as decoder

ALL = MODELS+("iv",)
CONTRASTS = ("V_S", "V_K", "S_K", "P_K", "Q_K", "V_P", "P_S")
PROMPT = ("V_L:S", "V_N:S", "V:V_L", "V:V_N", "V_L:V_N", "P_L:P", "P_N:P")


def scopes(d):
    q, s, g = d["question"], d["side"] != 0, d["gap"]
    return dict(all=np.ones_like(g), gap=g, original=~g, single=s, extra=q & ~s,
                residual=g & ~q & ~s, overlap=q & s, restored=q,
                foot=d["part"] == "foot", leg=d["part"] == "leg",
                foot_extra=(d["part"] == "foot") & q & ~s, leg_extra=(d["part"] == "leg") & q & ~s)


def joint(votes, y):
    errors = np.sum([v != y for v in votes], axis=0)
    return np.bincount(errors, minlength=4).tolist()


def panel(d, y, mask, interval=False):
    group, y = d["group"][mask], y[mask]
    result = dict(n=len(y), groups=len(set(group)))
    votes = {}
    for k in ALL:
        p = {key[len(k)+1:]: value[mask] for key, value in d.items() if key.startswith(k+"_")}
        if k == "iv":
            p.update({a: d[a][mask] for a in "DLENM"})
        votes[k] = p
        result[k] = dict(correct={a: int(sum(v == y)) for a, v in p.items()},
                         unanswered={a: int(sum(v == 0)) for a, v in p.items()})
        contrasts = [tuple(c.split("_")) for c in CONTRASTS]
        if "V_L" in p:
            contrasts.extend(tuple(c.split(":")) for c in PROMPT)
        result[k]["paired"] = {a+"-"+b: paired(p[b], p[a], y, group if interval else None)
                                for a, b in contrasts} if len(y) else {}
    result["joint"] = {a: joint([votes[k][a] for k in ALL], y) for a in ARMS}
    if "V_L" in votes["iv"]:
        for a in ("V_L", "V_N", "P_L", "P_N"):
            result["joint"][a] = joint([votes[k][a[0]] for k in MODELS]+[votes["iv"][a]], y)
    return result


def main(source, blind, pin, out):
    require(not out.exists(), "existing result")
    info = seal(blind, pin)
    require(info["code"] == digest(Path(decoder.__file__)) and info["plan"] == digest(PLAN), "drift")
    d = array(blind/"decisions.npz")
    budget = load(blind/"budget.json")
    y = truth(source, d)
    results = {key: panel(d, y, m, key == "all") for key, m in scopes(d).items()}
    outdata = dict(blind=pin, protocol=digest(PLAN), code=digest(Path(__file__)), seed=SEED, draws=REPS,
                   evidence_verified=False, split="exposed_train", panels=results, **budget)
    dump(out, outdata)
    for k in ALL:
        print(k, results["all"][k]["correct"], results["all"][k]["paired"]["V-S"])
    print("joint", results["all"]["joint"], digest(out))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("blind", type=Path)
    cli.add_argument("pin")
    cli.add_argument("out", type=Path)
    main(**vars(cli.parse_args()))
