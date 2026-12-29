"""Audit candidate groups and budget envelopes. Exercise scoring on synthetic IDs.

python -B scripts/mq145_audit.py MQ139 MQ144 NEW
No scoring of real predictions, no reading real answers, and no submission files.
The synthetic test copies only family, number of options and equality patterns.
"""
import argparse
from collections import Counter
from pathlib import Path

from mq8_data import digest,dump
from mq77_inputs import load,seal
from mq77_policy import require
from mq139_overlap import data
from mq141_requests import submissions
import mq144_budget as budget
import mq145_pairs as pairs
from mq145_precision import PLAN

PINS={"q4":"0d5ab25c3639d684452e60c1a0968e1f6d026de302942377d5e34824db5ca93e","q8":"e7d0865fafccb9d20fcd4d34b6201abbbb8cb0a205c876b35bc2e21df319e7d9","iv":"ed06108e908b2fa2b69e865c6a008b99aba873b0a8f66a1e011e6fb6007eff48"}


def budgets(model,roster,contracts,base):
    folder=base/model
    meta=seal(folder,PINS[model])
    require(meta["code"]==digest(Path(budget.__file__)) and meta["contracts"]==budget.CONTRACT and
            meta["source"]==budget.REVIEW,"cost source")
    panel=load(folder/"costs.json")
    arch=load(folder/"budget.json")
    require(arch["model"]==model and arch["revision"]==budget.REVISIONS[model],"cost model")
    counts=Counter()
    maximum=Counter()
    split=Counter()
    for r,contract,p in zip(roster,contracts,panel,strict=True):
        require(r["uid"]==contract["uid"]==p["uid"],"cost binding")
        n=contract["shifts"]
        possibilities=p["scenarios"]
        sizes=[n]
        if contract["part"]:
            sizes+=([n+2,n+2,n+4] if model=="iv" else [n+2])
        require(sizes==[z["inputs"] for z in possibilities],"cost shape")
        for j,x in enumerate(possibilities):
            width=16384//x["max_length"] if model=="iv" else 4
            require(x["batches"]==(x["inputs"]+width-1)//width and
                    0<x["tokens"]<=x["padded"]<=x["max_length"]*x["inputs"] and
                    x["tiles"]==possibilities[0]["tiles"]*(3 if j else 1),"cost bounds")
            counts["cases"]+=1
        counts["questions"]+=1
        counts["extra_batch_possible"]+=int(any(z["batches"]>1 for z in possibilities))
        for key in arch["bounds"]:
            lo,hi=min(z[key] for z in possibilities),max(z[key] for z in possibilities)
            if key=="max_length":
                split[key]=max(split[key],lo)
                maximum[key]=max(maximum[key],hi)
            else:
                split[key]+=lo
                maximum[key]+=hi
    require(arch["bounds"]=={k:[split[k],maximum[k]] for k in split},"full bill totals")
    return dict(counts=counts,bounds=arch["bounds"])


def concentration(rows,groups,contracts):
    """How often could the new rules affect a distinct source or exact wording?"""
    out={}
    seen={r["question"] for s in ("train","dev") for r in rows[s]}
    for label in ("geometry","direction","either"):
        selected=[(r,g) for r,g,c in zip(rows["test"],groups,contracts,strict=True)
                  if c["potential"]!="unchanged" and (label=="either" or c["potential"]==label)]
        subset={}
        for name in pairs.VIEWS:
            sizes=Counter(g[name] for _,g in selected)
            subset[name]=dict(units=len(sizes),largest=max(sizes.values()),singles=sum(
                x==1 for x in sizes.values()),top_three=sum(v for _,v in sizes.most_common(3)))
        texts=Counter(r["question"] for r,_ in selected)
        out[label]=dict(n=len(selected),images=len({r["sha"] for r,_ in selected}),
                        texts=len(texts),seen=sum(v for k,v in texts.items() if k in seen),groups=subset)
    return out


def exercise(rows,groups):
    """No production keys, media, text, option content or reference answers."""
    aliases={}
    def alias(x):
        return "g"+str(aliases.setdefault(x,len(aliases)))
    synthetic=[]
    refs=[]
    clusters=[]
    for i,(r,g) in enumerate(zip(rows,groups,strict=True)):
        n=len(r["options"])
        uid="sample-"+str(i)
        key="synthetic-"+str(i)
        synthetic.append(dict(uid=uid,key=key,options=list(pairs.LETTERS[:n]),
                              family=r["family"],sha=alias(r["sha"])))
        clusters.append(dict(uid=uid,**{k:alias(g[k]) for k in pairs.VIEWS}))
        refs.append(dict(id=key,n=n,answer=pairs.LETTERS[i%n],family=r["family"]))
    payload={}
    for m,model in enumerate(pairs.MODELS):
        cases=[]
        for i,r in enumerate(synthetic):
            n=len(r["options"])
            row={}
            for j,arm in enumerate(pairs.ARMS):
                def letter(s):
                    if (i+j+s+m)%29==0:
                        return ""
                    error=int((i+3*j+2*m)%7==0 or s>0 and (i+j+m)%11==0)
                    return pairs.LETTERS[(i+error-s)%n]
                row[arm]=dict(answers=[letter(s) for s in range(n)])
            cases.append(row)
        payload[model]=submissions(synthetic,cases)
    result,private=pairs.evaluate(synthetic,clusters,refs[::-1],payload)
    checks=Counter()
    for label in ("original","circular"):
        r=result[label]
        checks["records_"+label]=sum(len(d[arm][label]) for d in payload.values() for arm in pairs.ARMS)
        require(len(private[label])==len(refs),"trace coverage")
        for x in r["shared"].values():
            require(0<=x["wrong"]<=x["unhit"]<=len(rows),"shared errors")
        for tbl in r["by_group"].values():
            for arm,line in tbl["comparisons"].items():
                checks["comparisons"]+=len(pairs.MODELS)
                for m,model in enumerate(pairs.MODELS):
                    counts=r["official"][model]
                    net=counts["Full"]["correct"]-counts[arm]["correct"]
                    require(net==line["net"][m]==line["gain"][m]-line["harm"][m] and
                            line["p"][m]<=line["holm"][m]<=1 and len(line["ci95"][m])==2,
                            "paired summary")
        checks["official_calls"]+=len(pairs.MODELS)*len(pairs.ARMS)
    return dict(checks=checks,reps=result["reps"],seed=result["seed"],synthetic=True)


def main(prior,audit,out):
    rows,_=data(prior/"data",budget.DATA)
    seal(prior/"group",budget.GROUP)
    seal(prior/"contracts",budget.CONTRACT)
    groups=load(prior/"group/groups.json")["test"]
    contracts=load(prior/"contracts/requests.json")["test"]
    roster=rows["test"]
    for r,g,c in zip(roster,groups,contracts,strict=True):
        require(r["uid"]==g["uid"]==c["uid"] and len(r["options"])==c["shifts"] and
                budget.req.api.scope(r["question"],r["options"])==(c["part"],c["reason"]),"alignment")
    require(len(roster)==1107 and sum(c["shifts"] for c in contracts)==2770,"population")
    group=concentration(rows,groups,contracts)
    costs={m:budgets(m,roster,contracts,audit) for m in pairs.MODELS}
    check=exercise(roster,groups)
    require(check["checks"]==dict(records_original=23247,records_circular=58170,
                                  comparisons=144,official_calls=42),"audit coverage")
    out.mkdir()
    dump(out/"audit.json",dict(synthetic_checks=check,opportunities=group,costs=costs))
    dump(out/"seal.json",dict(data=budget.DATA,groups=budget.GROUP,contracts=budget.CONTRACT,
                              costs=PINS,plan=digest(PLAN),code=digest(Path(__file__)),
                              pairs=digest(Path(pairs.__file__)),files={"audit.json":digest(out/"audit.json")}))
    print(check)
    print(group)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("prior","audit","out"):
        p.add_argument(k,type=Path)
    main(**vars(p.parse_args()))
