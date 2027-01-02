"""Join MQ191 evaluation data only after validating the locked MQ192 predictions.

python -B scripts/mq192_score.py MQ191 MEASURE BLIND PIN NEW_DIR
Writes aggregate results and a private sealed table for a separate recount.
"""
import argparse
from pathlib import Path

import numpy as np
from mq191_score import code as prior_code, json_at, encode
from mq192_apply import (PRIOR, design, classify, anchors, code as locked, same, require,
                         array, receipt, seal, sources, measured, SENSORS, NAMES)
from mq192_stats import report, guide

SCORE = "1b319f5e9574d14b74b3ea755035317d6ee1736ef318a37760ac19fb1c7db0b1"


def code():
    return locked()+prior_code()+[SCORE]+sources("192_stats","192_score")


def tables(prior,measure,blind,pin):
    b = receipt(blind,pin,locked())
    receipt(measure,b["parent"],measured())
    w = array(measure/"observations.npz")
    p = array(blind/"blind.npz")
    same(design(w),p["bits"])
    same(classify(p["margin"],w["good"],p["bits"]),p["pred"])
    anchors(prior,p["margin"],p["pred"])
    require(receipt(prior/"scored",SCORE,prior_code())["parent"]==PRIOR,"target parent")
    t = array(prior/"scored/targets.npz")
    same(t["person"],w["clip"]//30)
    same(w["rows"],array(prior/"input/sensors.npz")["rows"])
    same([len(w["clip"]),t["reverse"].sum(),t["same"].sum()],[68,13,8])
    return w,p,t


def score(prior,measure,blind,pin,out):
    version = code()
    w,p,t = tables(prior,measure,blind,pin)
    outputs = {}
    old = json_at(prior/"scored/results.json")["routes"]
    for k,name in enumerate(SENSORS):
        r = report(p["pred"][:,k],w["stable"][:,k],t,w["clip"],name)
        prev = old[name]
        for key,z in {**prev["groups"],**prev["location"]}.items():
            if key in r["groups"]:
                a = r["groups"][key]
                same([a["n"],a["C"],*a["D"][:2]],[z["n"],z["C"],z["D"][0],z["D"][7]])
                u = prev["direction"][key]
                same(np.asarray(r["local"][key]["legs"][:2]).T,[u["correct"],u["wrong"],u["missing"]])
        outputs[name] = r
        for g in ("all","reverse"):
            a = r["groups"][g]
            print(name,g,"C",a["C"],"D",a["D"],"shared",a["common"])
    out.mkdir()
    encode(out/"results.json",dict(guide=dict(guide(),heads=NAMES[:-1]),routes=outputs))
    np.savez(out/"evaluation.npz",**t,clip=w["clip"])
    seal(out,version,parent=pin)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("prior","measure","blind","pin","out"):
        cli.add_argument(k,type=str if k=="pin" else Path)
    score(**vars(cli.parse_args()))
