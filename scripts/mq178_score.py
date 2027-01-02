"""Score frozen MQ178 using 242 MQ82 training proxies and locked P boxes.

python -B scripts/mq178_score.py RUNS BLIND PIN NEW_DIR
Only aggregates are published. The local hit mask supports independent recounts.
"""
import argparse
from pathlib import Path
import numpy as np
from mq8_data import digest, dump
from mq23_join import iou
from mq77_inputs import load, seal, MODELS
from mq77_policy import require
from mq83_check import KEYS
from mq150_data import run, same, HICO, LOCKED
from mq175_lock import compact
from mq178_readout import frozen
import mq178_stats as stats

PRIOR = "1108d913b1a8a5c292882a92f3dd9d1608bb7b88627692d96f3befd12b0b07f4"


def versions():
    return [KEYS,HICO,LOCKED,PRIOR,digest(Path(__file__)),digest(Path(stats.__file__))]


def evidence(root,x):
    data = run(root,"82_paths")/"data/keys"
    seal(data,KEYS)
    labels,orders = [],[]
    for j,m in enumerate(MODELS):
        with np.load(data/(m+"_score.npz"),allow_pickle=False) as prev:
            same(x["group"],prev["noun"])
            same(x["votes"][:,j,0],prev["baseline"])
            same(x["votes"][:,j,1],prev["direct"])
            labels.append(prev["y"])
            orders.append(prev["ref"])
    same(labels[0],labels[1])
    same(orders[0],orders[1])
    require(np.isin(labels[0],[-1,1]).all() and np.isin(orders[0],[-1,0,1]).all()
            and (orders[0]!=0).sum()==114, "training proxies")
    return labels[0],orders[0]


def boxes(root,x):
    old = run(root,"90_grounding")/"locked"
    seal(old,LOCKED)
    route = run(root,"128_hico")
    seal(route/"selected",seal(route/"blind",HICO)["selected"])
    ref = load(old/"evidence.json")
    picks = load(route/"selected/routes.json")
    groups = load(old/"decisions.json")
    keep = [(r,v,t) for r,v,t in zip(picks,ref,groups,strict=True) if t["panel"]=="transfer"]
    same(x["sha"],[r["sha"] for r,_,_ in keep])
    same(x["group"],[r["name"] for r,_,_ in keep])
    ok = []
    for i,(r,v,t) in enumerate(keep):
        require(r["sha"]==v["sha"]==t["sha"] and t["i"]==i and v["obj"] is not None,
                "box identity")
        for j,m in enumerate(MODELS):
            same(r["slot"] or x["votes"][i,j,0],x["votes"][i,j,3])
        b = r["boxes"]["P"]
        ok.append(b is not None and iou(b,v["obj"]) >= .5)
    return np.asarray(ok,dtype=bool)


def compare(report):
    history = Path(__file__).resolve().parents[1]/"reports/mq163_conflict/summary.json"
    old = load(history,PRIOR)["panels"]["transfer"]
    for k in ("all","clean"):
        z = report["scopes"][k]
        for f in ("n","groups","box"):
            same(z[f],old[k][f])
        for target in ("side","joint"):
            for m in MODELS:
                for a in ("X","P","C","D"):
                    same(z[target]["models"][m][a]["correct"],old[k][target][m]["methods"][a]["correct"])


def score(root,blind,pin,out):
    x = frozen(blind,pin)
    box = boxes(root,x)
    y,ref = evidence(root,x)
    result = stats.evaluate(x,y,box,ref)
    compare(result)
    out.mkdir()
    compact(out/"results.json",result)
    np.savez_compressed(out/"checks.npz",hits=x["votes"][:,:,0]==y[:,None],ref=ref,box=box)
    dump(out/"seal.json",dict(parent=pin,code=versions(),
         files={p.name:digest(p) for p in sorted(out.iterdir())}))
    for kind in ("side","joint"):
        for m,rows in result["scopes"]["all"][kind]["models"].items():
            print(kind,m,{k:v["correct"] for k,v in rows.items()},rows["R"]["contrast"])
    print("score seal",digest(out/"seal.json"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("root","blind","pin","out"):
        cli.add_argument(k,type=str if k=="pin" else Path)
    score(**vars(cli.parse_args()))
