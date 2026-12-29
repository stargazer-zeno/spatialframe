"""Bind raw training model outputs to exact visible requests for mq140_replay.

A lookup key includes the image identity, full prompt and marker placement.
Never accept a missing packet or substitute a different pose or readout.
"""
from hashlib import sha256
from pathlib import Path
from mq8_data import digest,read
from mq23_transfer import PREDICTIONS
from mq34_views import fingerprint,settings,specifications
from mq43_views import source as hand_code
from mq49_cross import PINS as QWEN
from mq77_inputs import seal,load
from mq77_policy import require
from mq91_backend import REVISION,SEED
from mq91_capture import code,design,INPUTS
from mq91_views import specifications_for,texts
from mq116_inputs import PINS as PROBE
from mq123_frozen import TABLE
import mq105_capture
import mq140_tokens


def geometry(i,spec):
    f = fingerprint(i,("v",spec["text"],spec["xy"],spec["swap"]))
    return i,f["prompt_sha"],f["geometry_sha"]


def token_data(root,pins,roster):
    versions,extra = {},{}
    for key,pin in zip(("q4","q8","iv"),pins,strict=True):
        meta=seal(root/key,pin)
        require(meta["inputs"]==roster and meta["code"]==digest(Path(mq140_tokens.__file__)), "token source")
        versions[key]=load(root/key/"summary.json")
        extra[key]=load(root/key/"counts.json")
        require(versions[key]["model"]==key and versions[key]["checks"]==10784,"letters")
    return versions,extra


def qwen(teacher,hand,lower,price,versions):
    table = load(price/"tokenwork/table.json",TABLE)
    fees = {t["i"]:t for t in table["rows"]}
    seq,aside,config = {},{},{}
    for key in ("q4","q8"):
        cfg = settings(teacher,key)
        require(all(cfg[k]==v for k,v in table["metadata"][key].items())
                and versions[key]["revision"]==cfg["revision"],"Qwen model")
        attrs = ("model","revision","torch","transformers","seed","attention","dtype","thinking","ids","pixels","batch")
        config[key]={k:cfg[k] for k in attrs}
        seal(teacher/key,PREDICTIONS[key+"/seal.json"])
        extras={}
        for t in read(teacher/key/"logits.jsonl"):
            if t["view"] in ("choice0","choice1"):
                k=(t["id"],t["prompt_sha"])
                require(t["id"]==t["image_id"] and k not in extras,"MQ8 binding")
                extras[k]=(int(t["view"][-1]),t["scores"])
        require(len(extras)==528,"MQ8 direct requests")
        aside[key]=extras
        bank={}
        for name,folder in (("hand",hand),("lower",lower)):
            info=load(folder/"blind/seal.json",QWEN[name])["inputs"]
            capture=seal(folder/key,info[key]["seal"])
            meta=load(folder/key/"config.json")["binding"]
            if name=="hand":
                require(meta["mq43"]==hand_code() and meta["part"]=="hand","hand code")
                meta=meta["base"]
            require(meta["historical"]==digest(teacher/key/"config.json") and meta["capture"]==info["capture"]
                    and all(meta[k]==cfg[k] for k in attrs) and meta["mode"]=="full"
                    and all(digest(Path(__file__).with_name(k+".py"))==v for k,v in meta["code"].items()),
                    "Qwen capture")
            jobs=read(folder/key/"logits.jsonl")
            require(len(jobs)==capture["inputs"],"incomplete Qwen")
            for t in jobs:
                k=t["i"],t["prompt_sha"],t["geometry_sha"]
                require(k not in bank,"ambiguous Qwen")
                bank[k]=t["scores"]
        seq[key]=bank
    require(len(fees)==609 and set(seq["q4"])==set(seq["q8"]),"Qwen coverage")
    return seq,aside,fees,config


def intern(base,probe,versions):
    rows = design(base/"inputs")
    root = Path((base/"train.path").read_text().strip())/"data"
    meta=seal(root,PROBE["capture"])
    require(meta["code"]==code() and meta["inputs"]==INPUTS and
            meta["metrics"]["model"]==versions["iv"]["revision"]==REVISION,"IV version")
    bank,images={},{}
    def put(i,spec,r,j):
        _,text,xy,swap=spec
        k=geometry(i,dict(text=text,xy=xy,swap=swap))
        require(k not in bank and r["tokens"][j]>0 and r["tiles"]>0,"ambiguous InternVL")
        bank[k]=r["logits"][j],r["tokens"][j],r["tiles"]
    for seq,(x,r) in enumerate(zip(rows,read(root/"raw.jsonl"),strict=True)):
        i=x["i"]
        jobs=specifications_for(x)
        require(i==r["i"] and seq==r["j"] and i not in images and [k for k,_,_ in jobs]==r["keys"]
                and len(jobs)==len(r["logits"])==len(r["tokens"]),"IV binding")
        images[i]=x
        for j,(k,_,spec) in enumerate(jobs):
            if k in ("D","LQ","EQ"):
                put(i,spec,r,j)
    seal(probe/"inputs",PROBE["inputs"])
    source=seal(probe/"raw",PROBE["raw"])
    require(source["inputs"]==PROBE["inputs"] and source["code"]==digest(Path(mq105_capture.__file__))
            and source["model"]==REVISION,"restored version")
    more={r["i"]:r for r in load(probe/"inputs/rows.json")}
    n=0
    for cap in load(probe/"raw/logits.json"):
        if cap["arms"]!=["restore"]:
            continue
        i=cap["i"]
        r=more[i]
        require(r["recovered"] and not r["h"] and all(r[k]==images[i][k] for k in
                ("question","options","part","photo")) and len(cap["logits"])==len(cap["tokens"])==2,
                "restore binding")
        specs,_=specifications(r,r["part"],{"pair":r["alt_xy"]})
        for j,(kind,t,xy,swap) in enumerate(specs[2:]):
            explicit=texts(t,r["part"],r["alt_h"],r["photo"]["sha"],swap)["E"]
            put(i,(kind,explicit,xy,swap),cap,j)
        n+=1
    require(n==42 and len(bank)==2*(609+2*435+42),"IV coverage")
    return bank,images,dict(model="InternVL3.5-8B",revision=REVISION,seed=SEED,
        versions=meta["metrics"]["versions"],tile_size=448,template="internvl2_5")


def lookup(row,model,item,state):
    banks,extras,fees,extra_tokens,iv,images=state
    side=row["block"]=="side"
    if not side:
        i=row["i"]
        x=images[i]
        require(row["sha"]==fees[i]["sha"]==x["photo"]["sha"] and
                all(row[k]==x[k] for k in ("part","question","options")),"request source")
    def provider(spec):
        require(spec["n"] in (0,2),"four slots not captured")
        if side:
            require(model!="iv" and spec["n"]==2,"unavailable side model")
            j,z=extras[model][row["key"],sha256(spec["text"].encode()).hexdigest()]
            return z,extra_tokens[model][row["uid"]][j],0
        k=geometry(i,spec)
        if model=="iv":
            return iv[k]
        direct = spec["n"]==2
        name = "direct" if direct else item["kind"]
        j = int(spec["text"]!=direct_text(row)) if direct else spec["swap"]
        return banks[model][k],fees[i]["costs"][name][model][j],0
    return provider


def direct_text(row):
    return "\n".join([row["question"],*row["options"],"Answer with the option letter only."])
