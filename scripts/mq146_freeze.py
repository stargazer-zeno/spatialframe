"""Freeze label-free original MirrorQA inputs for MQ146 and a separate training check.

python -B scripts/mq146_freeze.py MQ139 MQ141 MQ144 ASSETS NEW
Only here do we join public questions, images, budgets, groups and original IDs.
The job receives no reference answers or archived model responses.
"""
from collections import Counter
from pathlib import Path
import argparse
import json

from mq8_data import dump,digest
from mq77_inputs import seal,load
from mq77_policy import require
from mq139_inventory import PUBLIC,PINS,pinned
from mq139_overlap import data
from mq139_contract import potential
from mq141_preflight import frozen
from mq143_smoke import SAMPLE
from mq144_budget import DATA,GROUP,CONTRACT,req,REVISIONS,route
from mq145_pairs import MODELS,VIEWS,ARMS
from mq145_audit import PINS as COSTS

PLAN=Path(__file__).resolve().parents[1]/"reports/mq146_job/protocol.md"
SIZES={"full":(1107,2770,474,1112),"smoke":(4,10,3,4)}
FIELDS={"uid","key","family","image","sha","question","options","part","groups","costs","size"}


def counts(rows):
    return (len(rows),sum(len(r["options"]) for r in rows),sum(bool(r["part"]) for r in rows),
            sum(4 for r in rows if len(r["options"])==4))


def choose(rows,excluded):
    """Predeclared first eligible example per route, with no training-image reuse."""
    tests=(lambda r:r["part"]=="hand",
           lambda r:r["part"]=="foot" and bool(route(r["question"])[1]),
           lambda r:r["part"]=="leg" and potential(r["question"],r["part"])=="direction",
           lambda r:r["family"]=="animal4")
    picked=[]
    seen=set(excluded)
    for test in tests:
        match=next((r for r in rows if r["sha"] not in seen and test(r)),None)
        require(match is not None,"smoke stratum absent")
        picked.append(match)
        seen.add(match["sha"])
    return picked


def attach(r,v,g,meta,split):
    require(set(v)==PUBLIC and v["benchmark"]=="MirrorQA" and v["subset"]==split and
            r["uid"]==v["id"]==g["uid"] and not v["extra_images"] and
            v["image_sha256"]==r["sha"] and v["question"]==r["question"] and
            v["options"]==r["options"] and r["source"]==v["source_group"],"asset binding")
    h=r["sha"]
    require(v["image"] in (f"images/{h[:2]}/{h}.jpeg",f"images/{h[:2]}/{h}.png"),"image path")
    part,_=req.api.scope(r["question"],r["options"])
    rec={k:r[k] for k in ("uid","key","family","sha","question","options")}
    return dict(rec,part=part,image=v["image"],groups={k:g[k] for k in VIEWS},costs={},size=meta["size"])


def validate(rows,mode):
    require(counts(rows)==SIZES[mode] and
            all(len({r[k] for r in rows})==len(rows) for k in ("key","uid")),"roster")
    if mode=="full":
        require(Counter(r["family"] for r in rows)==dict(human2=725,animal2=104,animal4=278),
                "families")
        require([len({r["groups"][k] for r in rows}) for k in VIEWS]==[1099,1099,829,829],"groups")
    for r in rows:
        require(set(r)==FIELDS and set(r["groups"])==set(VIEWS) and
                set(r["costs"])==(set(MODELS) if mode=="full" else set()) and
                req.api.scope(r["question"],r["options"])[0]==r["part"],"schema")


def read_roster(folder,pin,mode):
    meta=seal(folder,pin)
    require(meta["mode"]==mode and meta["plan"]==digest(PLAN) and meta["source"]==DATA and
            meta["groups"]==GROUP and meta["contracts"]==CONTRACT and meta["budgets"]==COSTS and
            meta["revisions"]==REVISIONS and meta["arms"]==list(ARMS) and
            meta["code"]==digest(Path(__file__)),"input version")
    rows=load(folder/"rows.json")
    validate(rows,mode)
    return rows


def main(prior,first,audit,assets,out):
    rows,index=data(prior/"data",DATA)
    seal(prior/"group",GROUP)
    meta=seal(prior/"contracts",CONTRACT)
    require(meta["adapter"]==digest(Path(req.api.__file__)) and meta["data"]==DATA and
            meta["group"]==GROUP,"contract version")
    groups=load(prior/"group/groups.json")
    contracts=load(prior/"contracts/requests.json")
    excluded={r["sha"] for r in frozen(first/"inputs",SAMPLE)}
    budgets={}
    for k in MODELS:
        d=audit/k
        info=seal(d,COSTS[k])
        require(info["contracts"]==CONTRACT,"prior budget")
        budgets[k]=load(d/"costs.json")
    out.mkdir()
    summary={}
    for mode,split in (("full","test"),("smoke","train")):
        public=pinned(assets/"public_inputs"/f"MirrorQA_{split}.jsonl",PINS[split]).splitlines()
        records=[]
        for i,(r,line,g,c) in enumerate(zip(rows[split],public,groups[split],contracts[split],strict=True)):
            t=attach(r,json.loads(line),g,index[r["sha"]],split)
            require(c["uid"]==r["uid"] and c["part"]==t["part"] and
                    c["shifts"]==len(t["options"]) and
                    c["potential"]==potential(t["question"],t["part"]),"contract alignment")
            if mode=="full":
                for k,table in budgets.items():
                    require(table[i]["uid"]==t["uid"] and len(table)==len(public),"budget alignment")
                    t["costs"][k]=table[i]["scenarios"]
            records.append(t)
        if mode=="smoke":
            records=choose(records,excluded)
        validate(records,mode)
        for r in records:
            require((assets/r["image"]).is_file(),"missing image")
        d=out/mode
        d.mkdir()
        dump(d/"rows.json",records)
        dump(d/"seal.json",dict(mode=mode,plan=digest(PLAN),code=digest(Path(__file__)),source=DATA,
             groups=GROUP,contracts=CONTRACT,budgets=COSTS,public=PINS[split],revisions=REVISIONS,
             arms=list(ARMS),files={"rows.json":digest(d/"rows.json")}))
        pin=digest(d/"seal.json")
        require(read_roster(d,pin,mode)==records,"round trip")
        summary[mode]=dict(pin=pin,questions=len(records),shifts=counts(records)[1],
                           eligible=counts(records)[2],four=counts(records)[3],
                           images=len({r["sha"] for r in records}))
    dump(out/"manifest.json",summary)
    print(summary)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("prior","first","audit","assets","out"):
        p.add_argument(k,type=Path)
    main(**vars(p.parse_args()))
