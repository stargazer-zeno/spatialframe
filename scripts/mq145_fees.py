"""Audit real MQ141 model and tool ledgers, used by mq145_audit.

Track actual batches and logical policy requests separately. Inputs are frozen
training images and sealed first-run packets. No answers or repeat model calls.
"""
from collections import Counter
from pathlib import Path

from mq8_data import digest,read
from mq77_inputs import seal,load
from mq77_policy import require
from mq141_preflight import frozen
from mq143_smoke import SAMPLE,columns
from mq144_inputs import req,REVIEW,REVISIONS
from mq145_pairs import validate,MODELS,ARMS


def physical(key,packet):
    """Reconstruct a batch bill from ordered inputs without trusting the bill."""
    items=packet["jobs"]["unique"]
    raw=packet["packets"]
    require(key in MODELS and list(raw)==list(items) and raw and
            set(packet["jobs"]["index"].values())==set(raw),"physical input order")
    values=[x["tokens"] for x in raw.values()]
    require(all(type(n) is int and n>0 for n in values),"tokens")
    for k,v in items.items():
        require(k==req.checksum([v["view"],v["spec"]["text"]]),"visible key")
    blocks={p["tiles"] for p in raw.values()}
    require(len(blocks)==1,"mixed tiling")
    tiles,=blocks
    if key=="iv":
        require(1<=tiles<=13 and max(values)<4096,"InternVL layout")
        width=16384//max(values)
        views=len({x["view"] for x in items.values()})
    else:
        require(tiles==0,"unexpected Qwen tiles")
        width,views=4,len(items)
    batches=[values[i:i+width] for i in range(0,len(values),width)]
    padded=sum(max(b)*len(b) for b in batches)
    require(packet["bill"]==dict(tiles=tiles,calls=len(batches),padded=padded,encoded_views=views),
            "batch billing")
    return dict(inputs=len(values),batches=len(batches),tokens=sum(values),padded=padded,
                tiles=tiles*views,encoded_views=views,max_length=max(values))


def sensor_totals(rows,poses,observed):
    paid=Counter(failed=0)
    logical={a:Counter() for a in ARMS}
    for r,p,x in zip(rows,poses,observed,strict=True):
        require(r["uid"]==p["uid"]==x["uid"] and p["depth"]==(x["depth_seconds"] is not None),
                "sensor binding")
        require(set(x["bills"])==set(ARMS) and bool(r["part"])==("frame" in p["cache"]),
                "sensor scope")
        for k,packet in p["cache"].items():
            name="crop" if k.startswith("crop_") else k
            require(name in ("crop","frame","detect"),"unknown tool")
            paid[name]+=1
            paid["failed"]+=int(packet["failed"])
            if k=="detect":
                if packet["failed"]:
                    paid["uncertain_category_calls"]+=1
                else:
                    count=1+int(bool(packet["args"]["noun"]))
                    require(count==len(packet["value"]),"observed detector categories")
                    paid["known_categories"]+=count
        paid["depth_pairs"]+=int(p["depth"])
        for a,fees in x["bills"].items():
            logical[a].update(fees)
    return dict(physical=paid,logical=logical)


def model(key,rows,observed,base,pin,obs,assets):
    folder=base/key
    meta=seal(folder,pin)
    cfg=load(folder/"config.json")
    require(meta["sample"]==SAMPLE and meta["observed"]==obs and cfg["key"]==key and
            cfg["ids"]==columns(key) and cfg["revision"]==REVISIONS[key] and
            (cfg["batch_tokens"]==16384 if key=="iv" else cfg["batch"]==4),"model config")
    ref=load(base/"review"/(key+".json"))
    paid=Counter()
    charges={a:{"original":Counter(),"circular":Counter()} for a in ARMS}
    decisions=[]
    for row,x,z,y in zip(rows,observed,read(folder/"raw.jsonl"),ref["decisions"],strict=True):
        require(row["uid"]==z["uid"]==x["uid"],"packet identity")
        wanted=req.jobs(row,x["items"],key,req.image(assets,row))
        require(wanted==z["jobs"] and list(wanted["unique"])==list(z["jobs"]["unique"]),
                "job order drift")
        cost=physical(key,z)
        longest=cost.pop("max_length")
        paid["max_length"]=max(paid["max_length"],longest)
        paid.update(cost)
        result=req.decode(x["items"],wanted,z["packets"],key)
        require(result==y,"decode drift")
        decisions.append(result)
        for a,item in result.items():
            if not row["part"]:
                require(item==result["D1"],"fallback")
            for shift,fee in enumerate(item["fees"]):
                expected=req.api.requests(x["items"][a],shift,key)
                require(fee.get("inputs",0)==len(expected),"logical requests")
                for name in ("tokens","tiles"):
                    values=[z["packets"][wanted["index"][req.signature(
                        req.runtime.visible(task,x["items"][a]["part"]))]][name] for task in expected]
                    require(fee.get(name,0)==sum(values),"logical cost")
                charges[a]["circular"].update(fee)
                if not shift:
                    charges[a]["original"].update(fee)
    panels=req.submissions(rows,decisions)
    validate(rows,panels)
    require(ref["submissions"]==panels,"submission drift")
    result=dict(physical=paid,by_arm=charges)
    for which in ("original","circular"):
        result[which]=dict(inputs=sum(c[which]["inputs"] for c in charges.values()),
                           tokens=sum(c[which]["tokens"] for c in charges.values()),
                           records=sum(len(p[which]) for p in panels.values()))
    return result


def training(src,base,assets):
    rows=frozen(src/"inputs",SAMPLE)
    meta=seal(base/"review",REVIEW)
    require((base/"exit").read_text().strip()=="0" and meta["sample"]==SAMPLE,"first run")
    obs=seal(base/"observed",meta["observed"])
    poses=seal(base/"pose",obs["pose"])
    require(obs["sample"]==poses["sample"]==SAMPLE,"sensor version")
    x=read(base/"observed/data.jsonl")
    tools=sensor_totals(rows,read(base/"pose/data.jsonl"),x)
    report={k:model(k,rows,x,base,meta["models"][k],meta["observed"],assets) for k in MODELS}
    return dict(questions=len(rows),tools=tools,models=report)
