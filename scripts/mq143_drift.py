"""Trace differences and abstentions after the MQ143 no-answer smoke audit.

python -B scripts/mq143_drift.py MQ141_BASE GPU_RUN AUDIT PIN NEW
Summaries count repeated policy uses separately from actual score vectors.
"""
import argparse
from collections import Counter
from pathlib import Path
from mq8_data import digest, dump, read
from mq77_inputs import load, seal
from mq77_policy import require
from mq141_preflight import frozen
from mq143_smoke import ARMS, SAMPLE, REVISIONS, req


def native_key(row,model,s,jobs):
    item=req.api.prepare(row["question"],row["options"],"D1",None)
    job,=req.api.requests(item,s,model)
    spec=req.runtime.visible(job,None)
    return jobs["index"][req.signature(spec)]


def gap(packet,n):
    require(n in (2,4),"width")
    v=packet["scores"]
    require(len(v)==12 or (n==2 and len(v)==10),"letter logits")
    z=sorted(v[:2]+(v[10:12] if n==4 else []),reverse=True)
    return z[0]-z[1]


def trace(rows,obs,reference,run,model,stats):
    totals=Counter()
    history=[]
    ties=[]
    changes=Counter()
    archived=Counter()
    rows_seen=read(run/model/"raw.jsonl")
    results=load(run/"review"/(model+".json"))["decisions"]
    for row,x,z,ans in zip(rows,obs,rows_seen,results,strict=True):
        prev=reference[row["uid"]]["models"][model]
        require(row["uid"]==z["uid"]==x["uid"],"observation")
        width=len(row["options"])
        for s in range(width):
            key=native_key(row,model,s,z["jobs"])
            packet=z["packets"][key]
            margin=gap(packet,width)
            if key in prev["packets"]:
                old=prev["packets"][key]
                archived["direct_requests"]+=1
                archived["direct_ties"]+=int(gap(old,width)<=1e-12)
            blank=[a for a in ARMS if not ans[a]["answers"][s]]
            if blank:
                require("D1" in blank and margin<=1e-12 and
                        all(x["items"][a]["kind"]=="native" for a in blank),
                        "unexplained abstention")
                ties.append(dict(stratum=row["stratum"],shift=s,uses=len(blank),gap=margin))
                totals["blank_slots"]+=len(blank)
            for arm,before in prev.get("decoded",{}).items():
                if before["answers"][s]!=ans[arm]["answers"][s]:
                    require(arm=="D1" and key in prev["packets"] and width==2,
                            "unexpected drift requires separate review")
                    a,b=prev["packets"][key]["scores"][:2]
                    u,v=packet["scores"][:2]
                    history.append(dict(arm=arm,shift=s,stratum=row["stratum"],
                                        old_B_minus_A=b-a,new_B_minus_A=v-u))
        for arm in ("M","Max","D2","D1"):
            if ans[arm]["answers"][0]!=ans["Full"]["answers"][0]:
                changes[arm+"/"+x["items"]["Full"]["kind"]]+=1
    require(totals["blank_slots"]==stats["counts"]["abstentions"] and
            len(history)==stats["counts"]["changed_slots"],"audit totals")
    require(all(sum(v for key,v in changes.items() if key.startswith(a+"/"))==
                stats["arms"]["all"]["Full"]["vs_"+a] for a in ("D1","D2","M")),"changes")
    return dict(ties=ties,changed=history,history=archived,full_disagrees=changes)


def main(base,run,audit,pin,out):
    rows=frozen(base/"inputs",SAMPLE)
    spec=seal(audit,pin)
    review=seal(run/"review",spec["review"])
    require(review["sample"]==spec["sample"]==SAMPLE,"sample")
    seal(run/"observed",review["observed"])
    obs=read(run/"observed/data.jsonl")
    previous=load(base/"inputs/reference.json")
    stats=load(audit/"smoke.json")
    fees={a:Counter() for a in ARMS}
    for x in obs:
        for a,b in x["bills"].items():
            fees[a].update(b)
    records={}
    for model in REVISIONS:
        seal(run/model,review["models"][model])
        records[model]=trace(rows,obs,previous,run,model,stats["models"][model])
    out.mkdir()
    result=dict(tools_per_policy=fees,models=records)
    dump(out/"drift.json",result)
    dump(out/"seal.json",dict(code=digest(Path(__file__)),audit=pin,
         files={"drift.json":digest(out/"drift.json")}))
    print(result)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("base","run","audit","pin","out"):
        p.add_argument(k,type=str if k=="pin" else Path)
    main(**vars(p.parse_args()))
