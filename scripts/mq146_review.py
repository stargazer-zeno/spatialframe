"""Validate sealed MQ146 predictions and print a label-free job receipt.

python -B scripts/mq146_review.py full|smoke|archive BASE ASSETS RUN NEW
Archive mode replays MQ141 with its original seals, writing only to NEW.
"""
import argparse
from collections import Counter
from pathlib import Path
import json
import numpy as np

from mq8_data import dump,digest,read
from mq77_inputs import seal,load
from mq77_policy import require
from mq141_preflight import frozen
from mq143_smoke import SAMPLE
from mq144_inputs import REVIEW
from mq145_fees import physical,sensor_totals
from mq145_pairs import validate
from mq146_freeze import read_roster,counts,MODELS,ARMS,PLAN
import mq146_run as run
from mq146_run import req,tools


def receipt(obs,pose,rows,folder,archive):
    active=Counter()
    stream=[] if archive else read(folder/"pose/events.jsonl")
    expected=[]
    routes={a:Counter() for a in ARMS}
    for i,(r,p,x) in enumerate(zip(rows,pose,obs,strict=True)):
        require(p["uid"]==x["uid"]==r["uid"],"observation identity")
        if not archive:
            run.trace_check(p["cache"],p["attempts"])
            for call in p["attempts"]:
                start=dict(index=call["index"],name=call["name"],status="start")
                expected.extend([dict(uid=p["uid"],**entry) for entry in (start,call)])
                active["categories"]+=1
                active["category_failures"]+=int(call["status"]!="ok")
        maps=None
        path=folder/"observed"/f"{i}.npy"
        require(path.exists()==p["depth"],"depth map file")
        if p["depth"]:
            maps=np.load(path,allow_pickle=False)
            width,height=p["cache"]["frame"]["value"][0]
            require(maps.shape==(2,height,width) and np.isfinite(maps).all(),"depth data")
        cache=p["cache"]
        _,_,late=tools.dispatch(r,cache)
        require(late==p["depth"],"deferred state")
        items,bills,late=tools.dispatch(r,cache,depth=(lambda:maps) if maps is not None else None)
        require(not late and list(x["items"])==list(ARMS) and bills==x["bills"] and
                req.checksum(items)==req.checksum(x["items"]),"tool replay")
        for arm,item in items.items():
            routes[arm][item["kind"]]+=1
    require(stream==expected,"event log")
    total=sensor_totals(rows,pose,obs)
    if not archive:
        paid=total["physical"]
        require(paid["known_categories"]<=active["categories"] and
                paid["uncertain_category_calls"]==active["category_failures"],"detector reconciliation")
        paid.update(active)
    total["routes"]=routes
    return total


def check_packet(row,x,z,model,assets):
    require(row["uid"]==x["uid"]==z["uid"],"model row identity")
    im=req.image(assets,row)
    want=req.jobs(row,x["items"],model,im)
    require(want==z["jobs"] and list(want["unique"])==list(z["jobs"]["unique"]),"prompt order")
    for packet in z["packets"].values():
        require(len(packet["scores"])==12 and np.isfinite(packet["scores"]).all(),"raw scores")
    cost=physical(model,z)
    if row.get("costs"):
        require(cost_shape(cost) in row["costs"][model],"unexpected cost scenario")
    result=req.decode(x["items"],want,z["packets"],model)
    for a,d in result.items():
        require(len(d["answers"])==len(row["options"])==len(d["fees"]),"answer count")
        if not row["part"]:
            require(d==result["D1"] and not x["bills"][a],"fallback changed")
        for shift,fee in enumerate(d["fees"]):
            item=x["items"][a]
            asks=req.api.requests(item,shift,model)
            require(fee.get("inputs",0)==len(asks),"request bill")
            packets=[z["packets"][want["index"][req.signature(req.runtime.visible(q,item["part"]))]]
                     for q in asks]
            for k in ("tokens","tiles"):
                require(fee.get(k,0)==sum(p[k] for p in packets),"logical cost")
    return cost,result


def cost_shape(cost):
    return {k:v for k,v in cost.items() if k!="encoded_views"}


def export(rows,obs,folder,key,assets,old,out):
    decisions=[]
    paid=Counter()
    logical={a:dict(original=Counter(),circular=Counter()) for a in ARMS}
    for r,x,z in zip(rows,obs,read(folder/key/"raw.jsonl"),strict=True):
        cost,y=check_packet(r,x,z,key,assets)
        paid["max_length"]=max(paid["max_length"],cost.pop("max_length"))
        paid.update(cost)
        decisions.append(y)
        for a,d in y.items():
            for j,v in enumerate(d["fees"]):
                logical[a]["circular"].update(v)
                if j==0:
                    logical[a]["original"].update(v)
    files=req.submissions(rows,decisions)
    validate(rows,files)
    answers=dict(decisions=decisions,submissions=files)
    if old:
        require(answers==load(folder/"review"/(key+".json")),"archived answers or costs")
    else:
        dump(out/(key+".json"),answers)
    total=dict(physical=paid,by_arm=logical)
    for label in ("original","circular"):
        total[label]=dict(records=sum(len(p[label]) for p in files.values()),
                          inputs=sum(x[label]["inputs"] for x in logical.values()),
                          tokens=sum(x[label]["tokens"] for x in logical.values()),
                          blanks=sum(not v["prediction"] for p in files.values() for v in p[label]))
    return total


def inputs(folder,pin,archive):
    """Verify all three captures first, before decoding any of them."""
    device=(folder/"device").read_text().strip()
    names=("pose","observed",*MODELS)
    pins={k:digest(folder/k/"seal.json") for k in names}
    if archive:
        meta=seal(folder/"review",REVIEW)
        require((folder/"exit").read_text().strip()=="0" and meta["observed"]==pins["observed"] and
                all(meta["models"][k]==pins[k] for k in MODELS),"first run")
    for k in names:
        d=folder/k
        v=seal(d,pins[k])
        cfg=load(d/"config.json")
        require(v["sample"]==pin and cfg["uuid"]==device and device.startswith("GPU-"),"run binding")
        if k in MODELS:
            run.config(k,cfg)
            require(v["observed"]==pins["observed"],"model binding")
        elif k=="observed":
            from mq79_capture import DEPTH,SEED
            require(v["pose"]==pins["pose"] and cfg["seed"]==SEED and cfg["depth"]==DEPTH,"depth binding")
        else:
            from mq33_inputs import WEIGHTS
            require(cfg["seed"]==20261226 and cfg["weights"]==WEIGHTS and
                    all(cfg["versions"][z]==s for z,s in run.POSE.items()),"pose config")
        if not archive:
            producer=tools if k=="observed" else run
            require(v["code"]==digest(Path(producer.__file__)),"producer")
    return pins


def main(mode,base,assets,folder,out):
    old=mode=="archive"
    if old:
        pin=SAMPLE
        rows=frozen(base/"inputs",pin)
    else:
        pin=load(base/"inputs/manifest.json")[mode]["pin"]
        rows=read_roster(base/"inputs"/mode,pin,mode)
    pins=inputs(folder,pin,old)
    obs=read(folder/"observed/data.jsonl")
    tools_used=receipt(obs,read(folder/"pose/data.jsonl"),rows,folder,old)
    out.mkdir()
    scores={k:export(rows,obs,folder,k,assets,old,out) for k in MODELS}
    n,shifts,eligible,four=counts(rows)
    summary=dict(benchmark="MirrorQA",mode=mode,scored=False,questions=n,shifts=shifts,eligible=eligible,
                 four_way_orders=four,policies=ARMS,tools=tools_used,models=scores)
    for key,size in (("original",n),("circular",shifts)):
        require(all(x[key]["records"]==size*len(ARMS) for x in scores.values()),"coverage")
    dump(out/"summary.json",summary)
    tools.close(out,dict(sample=pin,mode=mode,models={k:pins[k] for k in MODELS},
                pose=pins["pose"],observed=pins["observed"],plan=digest(PLAN),code=digest(Path(__file__))))
    path=(out/"summary.json").resolve()
    print("MirrorQA",mode,"unscored","questions",n,"shifts",shifts,"arms",*ARMS)
    for key,v in scores.items():
        print(key,"original",v["original"],"circular",v["circular"],"actual",v["physical"])
    print("tools",dict(tools_used["physical"]))
    print("summary",path,digest(path),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("archive","full","smoke"))
    for k in ("base","assets","folder","out"):
        p.add_argument(k,type=Path)
    main(**vars(p.parse_args()))
