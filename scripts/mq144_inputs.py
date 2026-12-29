"""Build a label-free numerical audit roster bound to MQ91 and the MQ143 GPU run.

python -B scripts/mq144_inputs.py MQ141 GPU_RUN MQ91 NEW
Keep original request ordering. Only the aggregate layout.json is public.
"""
import argparse
from collections import Counter
from pathlib import Path

from mq8_data import digest,dump,read
from mq77_inputs import load,seal
from mq77_policy import require
from mq91_capture import design,code
from mq91_views import specifications_for
from mq116_inputs import PINS
from mq141_preflight import frozen
from mq143_drift import native_key,gap
from mq143_smoke import SAMPLE,req,REVISIONS,columns

PLAN=Path(__file__).resolve().parents[1]/"reports/mq144_precision/protocol.md"
REVIEW="36791e5f0b19807daf13fe526af476da9f73dd8dba07fc6da353031ff7778dd3"
LIMIT=16384
MODES=("mixed","copies","padded","direct","single")


def layouts(lengths,n):
    """Each list entry is (indices, padded width). Native shifts must come first."""
    require(n in (2,4) and n<=len(lengths) and all(type(t) is int and 0<t<4096 for t in lengths),
            "request lengths")
    size=LIMIT//max(lengths)
    mixed=[]
    for j in range(0,len(lengths),size):
        ids=tuple(range(j,min(j+size,len(lengths))))
        mixed.append((ids,max(lengths[t] for t in ids)))
    first,pad=mixed[0]
    require(n<=len(first),"split direct orders")
    direct=tuple(range(n))
    return dict(mixed=mixed,copies=[(direct+(0,)*(len(first)-n),pad)],padded=[(direct,pad)],
                direct=[(direct,max(lengths[:n]))],single=[((i,),lengths[i]) for i in direct])


def capture(base,run):
    rows=frozen(base/"inputs",SAMPLE)
    meta=seal(run/"review",REVIEW)
    require(meta["sample"]==SAMPLE and (run/"exit").read_text().strip()=="0","incomplete source")
    info=seal(run/"iv",meta["models"]["iv"])
    require(info["observed"]==meta["observed"] and
            seal(run/"observed",meta["observed"])["sample"]==SAMPLE,"observations")
    cfg=load(run/"iv/config.json")
    require(cfg["ids"]==columns("iv") and cfg["revision"]==REVISIONS["iv"]
            and cfg["batch_tokens"]==LIMIT,"native head")
    raw=read(run/"iv/raw.jsonl")
    return rows,raw


def historical(archive):
    root=Path((archive/"train.path").read_text().strip())/"data"
    meta=seal(root,PINS["capture"])
    require(meta["code"]==code() and meta["metrics"]["model"]==REVISIONS["iv"],"MQ91")
    entries=design(archive/"inputs")
    old={r["photo"]["sha"]:(r,x) for r,x in zip(entries,read(root/"raw.jsonl"),strict=True)}
    require(len(old)==609,"old image keys")
    return old


def main(base,run,archive,out):
    rows,raw=capture(base,run)
    old=historical(archive)
    earlier=load(base/"inputs/reference.json")
    counts=Counter()
    detail=[]
    for r,z in zip(rows,raw,strict=True):
        require(r["uid"]==z["uid"],"training order")
        n=len(r["options"])
        keys=list(z["jobs"]["unique"])
        require(keys==list(z["packets"]),"capture order")
        require(set(keys)==set(z["jobs"]["index"].values()),"request index")
        direct=[native_key(r,"iv",j,z["jobs"]) for j in range(n)]
        require(keys[:n]==direct,"direct order")
        packets=list(z["packets"].values())
        lengths=[x["tokens"] for x in packets]
        dims=layouts(lengths,n)
        current=dims["mixed"]
        require(z["bill"]["calls"]==len(current) and
                sum(len(seq)*p for seq,p in current)==z["bill"]["padded"],"batch cost")
        views=list(dict.fromkeys(v["view"] for v in z["jobs"]["unique"].values()))
        require(len(views)==z["bill"]["encoded_views"] and
                all(z["jobs"]["unique"][k]["view"]==views[0] for k in direct),"view order")
        counts["questions"]+=1
        counts["requests"]+=len(keys)
        counts["direct"]+=n
        counts["ties"]+=sum(gap(x,n)<=1e-12 for x in packets[:n])
        counts["multi_view"]+=int(len(views)>1)
        counts["extra_rows"]+=int(len(current[0][0])>n)
        counts["extra_padding"]+=int(current[0][1]>max(lengths[:n]))
        source=None
        if r["block"]=="common":
            u,x=old[r["sha"]]
            specs=specifications_for(u)
            require(x["i"]==u["i"] and x["keys"]==[q[0] for q in specs] and
                    x["tokens"][:n]==lengths[:n] and n==2 and x["tiles"]==z["bill"]["tiles"],
                    "legacy layout")
            for j,k in enumerate(direct):
                prior=earlier[r["uid"]]["models"]["iv"]["packets"][k]
                require(specs[j][2][1]==z["jobs"]["unique"][k]["spec"]["text"] and
                        x["logits"][j]==prior["scores"],"legacy binding")
            previous=layouts(x["tokens"],2)["mixed"]
            require(len(previous)==x["calls"] and
                    sum(len(seq)*p for seq,p in previous)==x["padded"],"legacy billing")
            counts["historical_orders"]+=2
            counts["historical_views_changed"]+=int(x["views"]!=len(views))
            counts["historical_first_batch_changed"]+=int(previous[0]!=current[0])
            counts["historical_direct_only"]+=int(len(specs)==2 and x["views"]==1)
            source=dict(views=x["views"],first=len(previous[0][0]),pad=previous[0][1],
                        logits=x["logits"][:2],direct_only=len(specs)==2 and x["views"]==1)
        detail.append(dict(uid=r["uid"],stratum=r["stratum"],keys=keys,views=views,
                           n=n,lengths=lengths,history=source,tiles=z["bill"]["tiles"]))
    require(counts["questions"]==21 and counts["requests"]==70 and counts["direct"]==46 and
            counts["historical_orders"]==18 and counts["ties"]==4,"scope")
    focus,=[d for d in detail if d["stratum"]=="common/local"]
    require(focus["history"]["direct_only"] and focus["history"]["pad"]==1882 and
            focus["lengths"]==[1882,1882,1903,1903],"legacy anchor")
    out.mkdir()
    dump(out/"rows.json",detail)
    dump(out/"layout.json",counts)
    dump(out/"seal.json",dict(sample=SAMPLE,review=REVIEW,legacy=PINS["capture"],plan=digest(PLAN),
         code=digest(Path(__file__)),files={p.name:digest(p) for p in out.iterdir()}))
    print(counts)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("base","run","archive","out"):
        parser.add_argument(name,type=Path)
    main(**vars(parser.parse_args()))
