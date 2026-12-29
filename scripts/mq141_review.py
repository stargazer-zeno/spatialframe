"""Audit the MQ141 CPU dry run or decode a finished GPU job, without QA labels.

python -B scripts/mq141_review.py archive INPUTS PIN NEW MQ8 MQ33 MQ79 CHECKS
python -B scripts/mq141_review.py live INPUTS PIN NEW ASSETS CHECKS RUN
Raw model responses are sealed before comparing requests with old observations.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np
from mq8_data import dump,read,digest,checked
from mq77_inputs import seal,load
from mq77_policy import require
from mq138_select import reader
from mq141_inputs import MODELS
from mq141_preflight import frozen
from mq141_tools import dispatch,close
import mq141_requests as req


def cache_trial(row,raw,maps):
    """Emulate deferred execution with real stored observations, never fake poses."""
    class Sensors:
        def joints(self,im,boxes):
            box,=boxes
            return [raw["joints"][raw["boxes"].index(box)]]
        def detect(self,im,name):
            return raw["det"][name]
    class Image:
        size=raw["boxes"][0][2:]
    cache={}
    _,_,late=dispatch(row,cache,Sensors(),Image())
    items,bills,remain=dispatch(row,cache,depth=maps if late else None)
    require(not remain and set(items)==set(req.api.ARMS),"incomplete sensor coverage")
    return items,bills,cache,late


def read_checks(base,pin):
    result={}
    for model in MODELS:
        root=base/model
        meta=seal(root,(base/(model+".sha256")).read_text().split()[0])
        require(meta["sample"]==pin,"preflight sample")
        result[model]=load(root/"summary.json")
        stats=result[model]["stats"]
        require(stats["compared"]==stats["match"] and stats["four_orders"]==8,"fee drift")
    return result


def archive(rows,src,pin,out,teacher,lower,depth,checks):
    audits=read_checks(checks,pin)
    ref=load(src/"reference.json")
    cap=Path((depth/"capture.path").read_text().strip())
    reader(teacher,lower,depth,cap)
    hand={r["id"]:r for r in checked(teacher,"teacher.jsonl","pose.seal.json")}
    lower_raw={r["sha"]:r for r in read(lower/"data/raw.jsonl")}
    images={r["sha"]:i for i,r in enumerate(load(depth/"data/images.json"))}
    pin_map=load(cap/"seal.json")["files"]
    stats=Counter()
    totals={k:Counter() for k in req.api.ARMS}
    for r in rows:
        if r["block"]!="common":
            continue
        if r["part"]=="hand":
            pose=hand[r["key"]]
            raw=dict(boxes=[[0,0,*pose["size"]]],joints=[pose["joints"]])
        else:
            raw=lower_raw[r["sha"]]
        def maps():
            key=f"maps/{images[r['sha']]}.npy"
            require(digest(cap/key)==pin_map[key],"map version")
            return np.load(cap/key,allow_pickle=False)
        items,bills,cache,late=cache_trial(r,raw,maps)
        reference=ref[r["uid"]]
        require(req.checksum(items)==req.checksum(reference["items"]),"changed decision")
        stats["decisions"]+=len(items)
        stats["depth_pairs"]+=int(late)
        for key in cache:
            stats["crops" if key.startswith("crop_") else key]+=1
        for k,v in bills.items():
            totals[k].update(v)
        for m,v in reference["models"].items():
            require(req.decode(items,v["jobs"],v["packets"],m)==v["decoded"],"replay drift")
            stats["slots"]+=2*len(items)
    early=load(src/"early.json")
    recheck=load(checks/"q8/early_checks.json")
    require(len(recheck)==len(early)*2==192,"two orders")
    counts={}
    for i,x in enumerate(early):
        r=x["row"]
        check=recheck[2*i:2*i+2]
        require(all(c["uid"]==r["uid"] and c["shift"]==s for s,c in enumerate(check)),"legacy order")
        a,b=[v["scores"] for v in x["pair"]]
        diff=np.array([a[1]-a[0],b[1]-b[0]])
        t=counts.setdefault(r["reason"],Counter())
        if np.min(np.abs(diff))<=1e-12:
            t["any_tie"]+=1
        elif np.signbit(diff[0])!=np.signbit(diff[1]):
            t["stable"]+=1
        else:
            t["repeat_A" if diff[0]<0 else "repeat_B"]+=1
        t["questions"]+=1
        t["matched"]+=sum(v["length"] and all(v["same"].values()) for v in check)
    for reason,t in counts.items():
        require(all(audits["q8"]["early"][reason][k]==n for k,n in t.items()),"early recount")
    out.mkdir()
    dump(out/"audit.json",dict(preflight=audits,archive=stats,logical=totals,live=False))
    print(stats,counts)
    close(out,dict(sample=pin,code=digest(Path(__file__))))


def compare(archive,old,packets,decoded,totals):
    totals["missing_old"]+=len(old.keys()-packets.keys())
    totals["without_old"]+=len(packets.keys()-old.keys())
    for key in old.keys() & packets.keys():
        p,q=packets[key],old[key]
        delta=np.abs(np.asarray(p["scores"][:10])-q["scores"])
        totals["max_abs"]=max(float(delta.max()),totals["max_abs"])
        totals["matched"]+=1
        totals["cost_drift"]+=int((p["tokens"],p["tiles"])!=(q["tokens"],q["tiles"]))
    if "decoded" in archive:
        for arm,before in archive["decoded"].items():
            after=decoded[arm]
            totals["compared_slots"]+=len(after["answers"])
            totals["changed_slots"]+=sum(a!=b for a,b in zip(before["answers"],after["answers"],strict=True))


def live(rows,src,pin,out,assets,checks,run):
    audit=read_checks(checks,pin)
    known=load(src/"reference.json")
    folder=run/"observed"
    obs=digest(folder/"seal.json")
    meta=seal(folder,obs)
    require(meta["sample"]==pin and seal(run/"pose",meta["pose"])["sample"]==pin,"tools")
    table=read(folder/"data.jsonl")
    totals,files={},{}
    out.mkdir()
    for m in MODELS:
        model=run/m
        files[m]=digest(model/"seal.json")
        info=seal(model,files[m])
        cfg=load(model/"config.json")
        require(info["sample"]==pin and info["observed"]==obs and cfg["key"]==m and
                cfg["revision"]==audit[m]["revision"] and cfg["ids"][-2:]==[34,35],"model source")
        stats=Counter()
        fees={a:Counter() for a in req.api.ARMS}
        decisions=[]
        for r,x,z in zip(rows,table,read(model/"raw.jsonl"),strict=True):
            require(z["uid"]==x["uid"]==r["uid"],"image binding")
            jobs=req.jobs(r,x["items"],m,req.image(assets,r))
            require(z["jobs"]==jobs,"prompt binding")
            packets=z["packets"]
            for k,v in packets.items():
                require(np.shape(v["scores"])==(12,) and np.isfinite(v["scores"]).all(),"raw columns")
                stats["four_orders"]+=int(jobs["unique"][k]["spec"]["n"]==4)
                stats["tokens"]+=v["tokens"]
                stats["logical_tiles"]+=v["tiles"]
            stats["encoded_tiles"]+=z["bill"]["encoded_views"]*z["bill"]["tiles"]
            stats["calls"]+=z["bill"]["calls"]
            stats["inputs"]+=len(packets)
            result=req.decode(x["items"],jobs,packets,m)
            decisions.append(result)
            for arm,item in result.items():
                fees[arm].update(item["fees"][0])
                stats["abstentions"]+=item["answers"].count("")
                stats["failed_tools"]+=x["bills"][arm].get("failed",0)
                if not r["part"]:
                    require(item["answers"]==result["D1"]["answers"] and not x["bills"][arm],
                            "unexpected intervention")
            prior=known[r["uid"]]["models"][m]
            compare(prior,prior["packets"],packets,result,stats)
        require(stats["four_orders"]==8,"missing four-way data")
        exports=req.submissions(rows,decisions)
        dump(out/(m+".json"),dict(decisions=decisions,submissions=exports))
        totals[m]=dict(counts=stats,first_order=fees)
    dump(out/"summary.json",totals)
    print(totals)
    close(out,dict(sample=pin,code=digest(Path(__file__)),models=files,observed=obs))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=["archive","live"])
    p.add_argument("src",type=Path)
    p.add_argument("pin")
    p.add_argument("paths",type=Path,nargs="+")
    a=p.parse_args()
    (archive if a.stage=="archive" else live)(frozen(a.src,a.pin),a.src,a.pin,*a.paths)
