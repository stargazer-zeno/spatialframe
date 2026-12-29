"""Verify an actual completed single-card MQ141 training smoke without answers.

python -B scripts/mq143_smoke.py MQ141_BASE GPU_RUN REVIEW_SHA NEW
Read the sealed captures, compare the original and cyclic answer ledgers, and
check letter columns independently. No accuracy or test data is involved.
"""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from mq8_data import digest, dump, read
from mq77_inputs import load, seal
from mq77_policy import require
from mq141_preflight import frozen
from mq143_slots import columns, decode, req, REVISIONS

SAMPLE="79488db49b8ae47a56b805e54d969ad6c742ee47df461685711a0a8742865ce4"
ARMS=req.api.ARMS


def status(answers):
    n=len(answers)
    require(n in (2,4) and all(x in tuple("ABCD"[:n])+("",) for x in answers),"native answer")
    if "" in answers:
        return "unanswered"
    if len({(ord(x)-65+j)%n for j,x in enumerate(answers)})==1:
        return "stable"
    return "letter" if len(set(answers))==1 else "other"


def compare(rows,decisions,arm):
    stats=Counter(n=0,stable=0,letter=0,other=0,unanswered=0,blank=0,blank_slots=0,
                  vs_D1=0,vs_D2=0,vs_M=0,requests=0,tokens=0)
    for row,result in zip(rows,decisions,strict=True):
        pred=result[arm]["answers"]
        require(len(pred)==len(row["options"]),"order count")
        stats["n"]+=1
        stats[status(pred)]+=1
        stats["blank"]+=int(pred[0]=="")
        stats["blank_slots"]+=pred.count("")
        for other in ("D1","D2","M"):
            stats["vs_"+other]+=int(pred[0]!=result[other]["answers"][0])
        charge=result[arm]["fees"][0]
        stats["requests"]+=charge.get("inputs",0)
        stats["tokens"]+=charge.get("tokens",0)
    return stats


def check_exports(rows,results,files):
    require(set(files)==set(ARMS) and all(set(x)==set(ARMS) for x in results),"arm coverage")
    for a in ARMS:
        expected=[dict(id=row["key"],shift=j,prediction=pred)
                  for row,z in zip(rows,results,strict=True) for j,pred in enumerate(z[a]["answers"])]
        require(files[a]["circular"]==expected and len(expected)==46 and
                files[a]["original"]==[v for v in expected if v["shift"]==0],"submission")
    return dict(original=len(rows)*len(ARMS),circular=len(expected)*len(ARMS))


def direct(row,model,packet,answers):
    item=req.api.prepare(row["question"],row["options"],"D1",None)
    n=len(row["options"])
    out=[]
    for j in range(n):
        job,=req.api.requests(item,j,model)
        spec=req.runtime.visible(job,None)
        key=packet["jobs"]["index"][req.signature(spec)]
        require(packet["jobs"]["unique"][key]["spec"]==spec,"prompt key")
        values=packet["packets"][key]["scores"]
        require(len(values)==12 and np.isfinite(values).all(),"nonfinite capture")
        ids=columns(model)
        ranked=sorted([(values[ids.index(32+k)],k) for k in range(n)],reverse=True)
        letter="" if ranked[0][0]-ranked[1][0]<=1e-12 else "ABCD"[ranked[0][1]]
        require(letter==answers[j],"direct letter")
        if n==4:
            require(decode(item,None,[values])["letter"]==letter,"four-slot transfer")
            out.append(letter or "blank")
    return out


def model_report(rows,observed,run,model,meta,stats,roster,device):
    d=run/model
    head=seal(d,meta["models"][model])
    cfg=load(d/"config.json")
    require(cfg["uuid"]==device and cfg["ids"]==columns(model) and cfg["revision"]==REVISIONS[model]
            and cfg["key"]==model and head["sample"]==SAMPLE and head["observed"]==meta["observed"],
            "capture identity")
    result=load(run/"review"/(model+".json"))
    decisions=result["decisions"]
    exports=check_exports(rows,decisions,result["submissions"])
    four=Counter()
    costs=Counter()
    for r,x,z,y in zip(rows,observed,read(d/"raw.jsonl"),decisions,strict=True):
        require(r["uid"]==x["uid"]==z["uid"],"binding")
        jobs=z["jobs"]
        packets=z["packets"]
        require(set(jobs["index"].values())==set(packets)==set(jobs["unique"]),"request coverage")
        for k,v in jobs["unique"].items():
            require(k==req.checksum([v["view"],v["spec"]["text"]]),"visual dedup")
        require(y==req.decode(x["items"],jobs,packets,model),"re-decoding")
        four.update(direct(r,model,z,y["D1"]["answers"]))
        costs["inputs"]+=len(packets)
        costs["tokens"]+=sum(p["tokens"] for p in packets.values())
        costs["calls"]+=z["bill"]["calls"]
        costs["padded"]+=z["bill"]["padded"]
        costs["logical"]+=sum(f.get("inputs",0) for a in ARMS for f in y[a]["fees"])
    t=stats["counts"]
    require(sum(four.values())==t["four_orders"]==8 and costs["tokens"]<=costs["padded"]
            and all(costs[k]==t[k] for k in ("inputs","tokens","calls")),"actual cost")
    require(t["matched"]+t["missing_old"]==roster["archived"] and
            t["matched"]+t["without_old"]==costs["inputs"] and
            t["compared_slots"]==roster["verified_slots"],"history")
    groups={}
    for name,include in (("all",lambda r:True),("eligible",lambda r:bool(r["part"])),
                         ("fallback",lambda r:not r["part"])):
        subset=[(r,y) for r,y in zip(rows,decisions,strict=True) if include(r)]
        rr,dd=zip(*subset)
        groups[name]={k:compare(rr,dd,k) for k in ARMS}
    for k,v in groups["all"].items():
        fees=stats["first_order"][k]
        require((v["tokens"],v["requests"])==(fees.get("tokens",0),fees.get("inputs",0)),"arm bill")
    require(sum(v["blank_slots"] for v in groups["all"].values())==t["abstentions"],"blanks")
    return dict(exports=exports,counts=t,arms=groups,four_way=four,charges=costs,
                capture_seconds=head["seconds"],peak_allocated=head["peak_bytes"],
                revision=cfg["revision"],seed=cfg["seed"])


def main(base,run,pin,out):
    require((run/"exit").read_text().strip()=="0","incomplete live run")
    rows=frozen(base/"inputs",SAMPLE)
    sample=load(base/"inputs/sample.json")
    require(sample["n"]==len(rows)==21 and sample["shifts"]==46,"sample")
    meta=seal(run/"review",pin)
    device=(run/"device").read_text().strip()
    obs=seal(run/"observed",meta["observed"])
    pose=seal(run/"pose",obs["pose"])
    require(all(v["sample"]==SAMPLE for v in (pose,obs,meta)) and device.startswith("GPU-")
            and all(load(run/k/"config.json")["uuid"]==device for k in ("pose","observed")),"tools")
    stats=load(run/"review/summary.json")
    observed=read(run/"observed/data.jsonl")
    actions=Counter()
    routes=Counter()
    for r,p,x in zip(rows,read(run/"pose/data.jsonl"),observed,strict=True):
        require(p["uid"]==r["uid"]==x["uid"] and p["depth"]==(x["depth_seconds"] is not None),"pose rows")
        for name,v in p["cache"].items():
            actions["crop" if name.startswith("crop_") else name]+=1
            actions["failed"]+=int(v["failed"])
        actions["depth_pairs"]+=int(p["depth"])
        routes[x["items"]["Full"]["kind"]]+=1
    models={k:model_report(rows,observed,run,k,meta,stats[k],sample["models"][k],device)
            for k in REVISIONS}
    report=dict(questions=len(rows),actions=actions,full_routes=routes,models=models)
    out.mkdir()
    dump(out/"smoke.json",report)
    dump(out/"seal.json",dict(sample=SAMPLE,review=pin,code=digest(Path(__file__)),
         files={"smoke.json":digest(out/"smoke.json")}))
    for k,v in models.items():
        print(k,v["exports"],v["counts"])
    print(actions,routes)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ("base","run","pin","out"):
        parser.add_argument(k,type=str if k=="pin" else Path)
    main(**vars(parser.parse_args()))
