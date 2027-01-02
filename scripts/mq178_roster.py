"""Seal MQ178 requests, pose order, historical controls and token accounting.

python -B scripts/mq178_roster.py RUNS NEW_PANEL
No scoring archives or proxy fields are decoded. Only support.json is aggregate.
"""
import argparse
from collections import Counter
from pathlib import Path
import numpy as np
from mq8_data import digest, dump
from mq61_score import array
from mq77_inputs import load, seal, MODELS, MAP, SEALS, capture
from mq77_policy import require, order, sign
from mq85_views import history
from mq150_data import same, run
from mq163_lock import frozen
from mq164_inputs import bind, transfer, HICO
from mq176_views import REV
import mq178_views as views

PROTOCOL = Path(__file__).resolve().parents[1]/"reports/mq178_hands/protocol.md"
PLAN = "c5aaea5d98d7b17362349f0b5362a8b306acc7b4310b793b92a823beb0e96590"
BASE = ("X","D","N","P","C")


def versions():
    require(digest(PROTOCOL) == PLAN, "protocol drift")
    return [PLAN,HICO,digest(Path(__file__)),digest(Path(views.__file__))]


def fees(state, active, direct, colored, named):
    """Cost of the actual fallback path. Active geometry can agree with X."""
    dual = state == 3
    require(np.isin(state,[-1,0,1,2,3]).all() and active.dtype == bool and
            not np.any(active & ~dual), "geometry without a pair")
    backup = np.where(abs(state) == 1,0,direct)
    x = backup.copy()
    x[dual] = colored
    n = backup.copy()
    n[dual] = named
    return np.stack([x,direct,n,np.where(active,0,x),x],axis=-1)


def archive(root):
    _,early,timed,rows = bind(root)
    init = array(early/"transfer.npz")
    images = [r for r in rows if r["panel"]=="transfer"]
    frozen(run(root,"163_conflict")/"blind",HICO)
    _,z = transfer(root,init,images)
    ix = np.flatnonzero(z["state"] == 3)
    same(ix,[r["i"] for r in images])
    same(z["h"][ix],[r["h"] for r in images])
    paired = z["state"] == 3
    single = abs(z["state"]) == 1
    same(abs(z["h"]),paired.astype(int))
    same(z["X"][~paired],np.where(single[:,None],z["state"][:,None],z["D"])[~paired])
    same(z["P"][~z["active"]],z["X"][~z["active"]])
    old = run(root,"60_transfer")
    jobs = old/"pose/jobs.json"
    links = load(old/"pose/map.json",MAP[1])
    refs = load(old/"score/seal.json",SEALS[2])["captures"]
    dual = [i for i,v in enumerate(links) if v["count"] == 2 and v["action"] is not None]
    same(dual,ix)
    direct = [v["direct"] for v in links]
    marks = [links[i]["action"][0] for i in dual]
    report = load(timed/"cost.json")
    logged,controls,stored = [],[],[]
    for j,m in enumerate(MODELS):
        a = array(timed/("transfer_"+m+".npz"))
        past = history(timed.parent,m)[4:4+len(ix)]
        require(len(past) == views.N and all(r["panel"]=="transfer" for r in past),"MQ84")
        same(ix,[r["i"] for r in past])
        same(ix,a["rows"])
        same(a["L"],z["X"][:,j])
        same(a["direct"],z["D"][:,j])
        same(a["N"][~paired],a["L"][~paired])
        raw,tok,rev = capture(run(root,"60_"+m+"_train")/"run",refs[m],m,jobs,len(load(jobs)))
        require(rev == REV[m] and tok.shape[1] == 2, "historical run")
        same(sign(order(raw[direct],True).mean(1)),z["D"][:,j])
        same(raw[marks], [r["arms"]["L"]["scores"] for r in past])
        same(tok[marks], [r["arms"]["L"]["tokens"] for r in past])
        colors = order(raw[marks])
        same(sign(colors.mean(1))*z["h"][ix],z["X"][ix,j])
        neutral = order([r["arms"]["N"]["scores"] for r in past])
        same(sign(neutral.mean(1))*z["h"][ix],a["N"][ix])
        named = np.array([sum(r["arms"]["N"]["tokens"]) for r in past])
        totals = report[m]["panels"]["transfer"]["tokens"]
        same([tok[marks].sum(), named.sum()],[totals["L"],totals["N"]])
        logged.append(fees(z["state"],z["active"],tok[direct].sum(1),tok[marks].sum(1),named))
        stored.append(colors)
        controls.append(np.stack([z["X"][:,j],z["D"][:,j],a["N"],z["P"][:,j],z["C"][:,j]],1))
    data = dict(ix=ix,baseline=np.stack(controls,1),tokens=np.stack(logged,1),color=np.stack(stored,1),
                **{k:z[k] for k in ("active","state","clean","group","sha","h")})
    require(np.isin(data["baseline"],[-1,1]).all(), "missing archived side")
    same(2*(data["tokens"]>0).sum(0),[[354,484,354,114,354]]*2)
    return images,data


def create(root,out):
    src = versions()
    images,data = archive(root)
    requests,stamps = [],[]
    for r in images:
        req = {k:v for k,v in r["im"].items() if k != "i"}
        _,_,stamp = views.render(req)
        require(r["stamps"]["L"] == [[s,stamp["texts"]["L"]] for s in stamp["rgb"]],
                "historical RGB")
        requests.append(req)
        stamps.append(stamp)
    require(len({s for z in stamps for s in z["rgb"]}) == 2*views.N, "duplicate views")
    ix,g,clean = data["ix"],data["group"],data["clean"]
    same([len(g),len(set(g)),len(ix),len(set(g[ix])),sum(clean),len(set(g[clean])),
          sum(clean[ix]),sum(data["active"]),sum(abs(data["state"])==1)],
         [242,25,128,22,210,23,108,120,65])
    require(len({(k,bool(v)) for k,v in zip(g,clean,strict=True)}) == 25, "noun exclusion")
    out.mkdir()
    np.savez_compressed(out/"history.npz",**data)
    dump(out/"requests.json",requests)
    dump(out/"stamps.json",stamps)
    dump(out/"pilot.json",{k:data["color"][:8,j].tolist() for j,k in enumerate(MODELS)})
    scope = dict(n=242,nouns=25,dual=128,dual_nouns=22,single=65,direct=49,geometry=120,
                 clean=210,clean_dual=108,clean_nouns=23,
                 clean_dual_nouns=len(set(g[ix][clean[ix]])),largest=max(Counter(g).values()))
    dump(out/"support.json",scope)
    dump(out/"seal.json",dict(version=src, files={p.name:digest(p) for p in sorted(out.iterdir())}))
    print(scope)
    print("panel",digest(out/"seal.json"))


def panel(path,pin):
    require(seal(path,pin)["version"] == versions(), "panel code")
    return array(path/"history.npz")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("out",type=Path)
    create(**vars(cli.parse_args()))
