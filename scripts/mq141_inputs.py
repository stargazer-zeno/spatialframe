"""Freeze an answer-free MQ141 sample, matching archived sensors and scores.

python -B scripts/mq141_inputs.py ASSETS RUN140 MQ8 MQ33 MQ79 HAND43 LOWER43 MQ91 MQ105 MQ122 EARLY OUT
The early two-column native head is never inserted into a ten-column replay.
"""
from collections import Counter
from pathlib import Path
import argparse
import json
import numpy as np
from mq8_data import digest,dump,read
from mq61_score import array
from mq77_inputs import load,seal
from mq77_policy import require
from mq138_select import reader
from mq139_inventory import pinned,PINS,PUBLIC
from mq140_inputs import bound,MODELS
import mq140_archive as archive
import mq141_requests as req

ROSTER="0013c1ade68255c7242d50dded770b6620054c134d3dfe1878cf90b7a7b5cd84"
HISTORY="12782604061e5f97e55e8f7ae437ad863107932d89272d79679051bb86b6adac"
OLD="3cf5430d6cbdc9a68402c79287c54effcbe842ad3c03cb36951f61d5de2e8985"
RAW="0640d046fda8954cb788020860604f408853ac66f46f8032632679d148633791"
PLAN=Path("reports/mq141_smoke/protocol.md")


def select(rows,queue,controls):
    count=Counter()
    selected=[]
    for i,r in enumerate(rows):
        group=r["block"]
        if group=="common":
            group+="/"+controls[r["uid"]]
            quota=1
        else:
            job=queue[r["uid"]]
            require(job["shifts"]==len(r["options"]) and job["need_pose"]==bool(r["part"]),"queue")
            group+="/"+job["category"]
            quota=2
        if count[group]<quota:
            selected.append(dict(r,ordinal=i,stratum=group))
            count[group]+=1
    return selected


def bind(assets,rows):
    path=assets/"public_inputs/MirrorQA_train.jsonl"
    public=[json.loads(x) for x in pinned(path,PINS["train"]).splitlines()]
    images={t["id"]:t for t in public}
    require(len(rows)==len(images)==len(public)==2247,"roster")
    for r in rows:
        t=images[r["uid"]]
        require(set(t)==PUBLIC and t["subset"]=="train" and t["benchmark"]=="MirrorQA"
                and t["image_sha256"]==r["sha"] and not t["extra_images"]
                and all(t[k]==r[k] for k in ("question","options")),"image binding")
        r["image"]=t["image"]


def early_rows(old,rows,revision):
    cfg=load(old/"inputs.json",OLD)
    meta=load(old/"sealed.json",RAW)
    require(digest(old/"predictions.jsonl")==meta["predictions"] and
            digest(old/"probe.py")==cfg["script"] and meta["n"]==len(cfg["selected"])==96
            and cfg["revision"]==revision and cfg["letters"]==[32,33] and cfg["batch_size"]==1
            and cfg["size"]==dict(shortest_edge=65536,longest_edge=524288),"early capture")
    require(digest(Path("data/annotations/native_final_review_v2/train_inputs.jsonl"))==
            cfg["data"]["train_inputs.jsonl"],"early questions")
    lookup={r["key"]:r for r in rows}
    data=read(old/"predictions.jsonl")
    result=[]
    require(len(data)==192 and len(lookup)==len(rows),"lengths")
    for i,t in enumerate(cfg["selected"]):
        r=lookup[t["id"]]
        require(t["sha"]==r["sha"] and r["block"]=="pending" and
                (r["part"]=="hand" or r["reason"]=="side"),"early sample")
        pair=data[2*i:2*i+2]
        for s,x in enumerate(pair):
            z=x["scores"]
            require(x["id"]==r["key"] and x["rot"]==s and x["length"]>0 and
                    x["options"]==req.api.options_at(r,s) and np.shape(z)==(2,) and
                    np.isfinite(z).all() and x["letter"]=="AB"[np.argmax(z)],"early output")
        result.append(dict(row=r,pair=pair))
    require(len({k["row"]["uid"] for k in result})==96,"repeat")
    return result


def main(assets,base,teacher,lower,depth,h43,l43,iv,probe,price,old,out):
    history=seal(base/"blind",HISTORY)
    require(history["inputs"]==ROSTER and history["arms"]==list(req.api.ARMS)
            and history["models"]==list(MODELS),"previous version")
    rows=bound(base/"inputs",ROSTER)
    bind(assets,rows)
    queue={r["uid"]:r for r in load(base/"inputs/queue.json")}
    controls=array(base/"blind/common.npz")
    full=history["arms"].index("Full")
    routes={k:str(r[full]) for k,r in zip(controls["uid"],controls["routes"],strict=True)}
    selected=select(rows,queue,routes)
    require(len(selected)==len({r["sha"] for r in selected})==21 and
            len(set(routes.values()))==9 and {r["part"] for r in selected if r["part"]}==
            {"hand","foot","leg"} and len(queue)==1638,"strata")
    versions,extra=archive.token_data(base,history["tokens"],ROSTER)
    early=early_rows(old,rows,versions["q8"]["revision"])
    banks,aside,costs,_=archive.qwen(teacher,h43,l43,price,versions)
    ivbank,images,_=archive.intern(iv,probe,versions)
    state=banks,aside,costs,extra,ivbank,images
    connect=reader(teacher,lower,depth,Path((depth/"capture.path").read_text().strip()))
    old_data=dict(common=controls,side=array(base/"blind/side.npz"))
    info={m:Counter() for m in MODELS}
    reference={}
    for r in selected:
        uid=r["uid"]
        rgb=req.image(assets,r)
        block=r["block"]
        run=connect(r["part"],r["sha"],r["key"]) if block=="common" else None
        items=req.decisions(r,None if run is None else lambda q,part,a:run(q,a))
        entry=reference[uid]=dict(items=items,models={})
        for m in MODELS:
            jobs=req.jobs(r,items,m,rgb)
            v=entry["models"][m]=dict(jobs=jobs,packets={})
            info[m]["inputs"]+=len(jobs["unique"])
            if block=="pending" or block=="side" and m=="iv":
                continue
            for arm,it in items.items():
                fetch=archive.lookup(r,m,it,state)
                for shift in range(len(r["options"])):
                    for ask in req.api.requests(it,shift,m):
                        spec=req.runtime.visible(ask,it["part"])
                        key=jobs["index"][req.signature(spec)]
                        z,n,t=fetch(spec)
                        payload=dict(scores=z,tokens=n,tiles=t)
                        require(v["packets"].setdefault(key,payload)==payload,"conflicting reference")
            info[m]["archived"]+=len(v["packets"])
            v["decoded"]=req.decode(items,jobs,v["packets"],m)
            a=old_data[block]
            j=list(a["uid"]).index(uid)
            for k,arm in enumerate(req.api.ARMS):
                expect=a["answers"][j,k,MODELS.index(m)]
                pred=v["decoded"][arm]["answers"]
                require([{"A":-1,"B":1,"":0}[s]*(-1)**i for i,s in enumerate(pred)]==
                        expect.tolist(),"native drift")
                info[m]["verified_slots"]+=len(pred)
    stats=dict(n=len(selected),shifts=sum(len(r["options"]) for r in selected),
               strata=Counter(r["stratum"] for r in selected),models=info,
               legacy=Counter(x["row"]["reason"] for x in early))
    out.mkdir()
    for k,data in dict(rows=selected,reference=reference,early=early,sample=stats).items():
        dump(out/(k+".json"),data)
    dump(out/"seal.json",dict(source=ROSTER,history=HISTORY,legacy=[OLD,RAW],plan=digest(PLAN),
         code=digest(Path(__file__)),renderer=digest(Path(req.__file__)),
         files={f.name:digest(f) for f in out.iterdir()}))
    print(stats,digest(out/"seal.json"))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("paths",type=Path,nargs=12)
    main(*p.parse_args().paths)
