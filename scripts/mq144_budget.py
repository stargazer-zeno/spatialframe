"""Bound the native MirrorQA evaluation with frozen text and image dimensions.

python -B scripts/mq144_budget.py MODEL MQ139 MQ141 GPU_RUN MQ8 MODELS NEW
No answers, pixels, inference, or cross-question reuse. Check all first-run
training lengths before calculating possible request sequences for the test.
"""
import argparse
from collections import Counter
import os
from pathlib import Path

from mq32_subject import route
from mq8_data import digest,dump,read
from mq77_inputs import load,seal
from mq77_policy import require
from mq91_views import layout
from mq139_overlap import data
from mq140_tokens import setup
from mq143_smoke import SAMPLE,frozen
from mq144_inputs import req,REVIEW,REVISIONS,LIMIT,PLAN

DATA="3209a1b834ef4d3ba8ef7108a55375ecef6da379fb43655f08a6be0828ef4ec0"
GROUP="16d7bf8356ca3f7bf060a36af96c25acb6819f761946e7fa145123e3f90c742f"
CONTRACT="708d4138f9420891e1bc77241e6b9f4f2714617121c1d9d97caf1956f276339c"


def lengths(model,teacher,models):
    tok,template,revision,pro=setup(model,teacher,models)
    require(revision==REVISIONS[model],"model revision")
    def count(text,size):
        ids=tok.encode(template(text),add_special_tokens=False)
        if model=="iv":
            a,b=layout(size)
            tiles=a*b+int(a*b>1)
            require(ids.count(151671)==256,"image placeholder")
            return len(ids)+256*(tiles-1),tiles
        ip=pro.image_processor
        patches=ip.get_number_of_image_patches(*size[::-1])
        require(patches%ip.merge_size**2==0 and ids.count(pro.image_token_id)==1,"image patches")
        return len(ids)-1+patches//ip.merge_size**2,0
    return count


def baseline(model,base,run,index,count):
    rows=frozen(base/"inputs",SAMPLE)
    info=seal(run/"review",REVIEW)
    folder=run/model
    require(seal(folder,info["models"][model])["sample"]==SAMPLE,"first run")
    n=0
    for r,z in zip(rows,read(folder/"raw.jsonl"),strict=True):
        require(r["uid"]==z["uid"],"first-run order")
        for k,v in z["jobs"]["unique"].items():
            t=z["packets"][k]
            size=tuple(index[r["sha"]]["size"])
            require(count(v["spec"]["text"],size)==(t["tokens"],t["tiles"]),"training length drift")
            n+=1
    require(n==dict(q4=60,q8=60,iv=70)[model],"first-run coverage")
    return n


def prompts(r,model):
    """Enumerate all distinct text forms per possible marked pair, without points."""
    q=r["question"]
    opts=r["options"]
    item=req.api.prepare(q,opts,"D1",None)
    n=len(opts)
    base=[]
    for s in range(n):
        ask,=req.api.requests(item,s,model)
        base.append(req.runtime.visible(ask,None)["text"])
    require(len(set(base))==len(base),"repeated native prompt")
    part=item["part"]
    if not part:
        return base,[]
    def marker(swap,order):
        query=dict(question=q,xy=None,swap=swap)
        if order:
            query["order"]=order
        return req.runtime.visible(query,part)["text"]
    extra=[marker(j,None) for j in (False,True)]
    if model=="iv":
        named=[marker(j,1) for j in (False,True)]
        require(named==[marker(j,-1) for j in (True,False)],"side legend")
        extra.extend(named)
    return base,extra


def cost(model,values,tiles,marked):
    require(values and min(values)>0,"token length")
    width=4
    if model=="iv":
        require(1<=tiles<=13 and max(values)<4096,"tile or context limit")
        width=LIMIT//max(values)
    groups=[values[i:i+width] for i in range(0,len(values),width)]
    return dict(inputs=len(values),batches=len(groups),tokens=sum(values),
                padded=sum(len(x)*max(x) for x in groups),
                tiles=tiles*(3 if marked else 1),max_length=max(values))


def summarize(rows):
    groups={}
    for key in ("primary","near","wording","combined"):
        histogram=Counter(Counter(x[key] for x in rows).values())
        require(sum(k*n for k,n in histogram.items())==len(rows),"group coverage")
        groups[key]=dict(groups=sum(histogram.values()),singles=histogram[1],largest=max(histogram))
    return dict(groups)


def main(model,prior,base,run,teacher,models,out):
    require(os.environ.get("CUDA_VISIBLE_DEVICES")=="","CPU only")
    import torch,transformers
    torch.set_num_threads(1)
    rows,index=data(prior/"data",DATA)
    seal(prior/"group",GROUP)
    meta=seal(prior/"contracts",CONTRACT)
    require(meta["data"]==DATA and meta["group"]==GROUP and
            meta["adapter"]==digest(Path(req.api.__file__)),"frozen adapter")
    ordered=load(prior/"contracts/requests.json")["test"]
    group=load(prior/"group/groups.json")["test"]
    count=lengths(model,teacher,models)
    matched=baseline(model,base,run,index,count)
    totals=Counter()
    family=Counter()
    outcomes=Counter()
    records=[]
    original=[]
    costs=[]
    for r,e,g in zip(rows["test"],ordered,group,strict=True):
        require(r["uid"]==e["uid"]==g["uid"] and
                req.api.scope(r["question"],r["options"])==(e["part"],e["reason"]),"scope changed")
        size=tuple(index[r["sha"]]["size"])
        direct,extra=prompts(r,model)
        pairs=[count(t,size) for t in direct+extra]
        lens=[t for t,_ in pairs]
        n=len(direct)
        require(n==e["shifts"] and len({b for _,b in pairs})==1,"shifts or views")
        tiles=pairs[0][1]
        family[r["family"]]+=1
        outcomes[e["potential"]]+=1
        totals["questions"]+=1
        totals["eligible"]+=int(bool(e["part"]))
        totals["shifts"]+=n
        totals["four"]+=int(n==4)*n
        if e["part"] in ("foot","leg"):
            totals["lower"]+=1
            totals["categories"]+=1+int(bool(route(r["question"])[1]))
        for shift in range(n):
            records.append(dict(uid=r["uid"],shift=shift,prediction=""))
        original.append(records[-n])
        scenarios=[cost(model,lens[:n],tiles,False)]
        if extra:
            if model=="iv":
                scenarios.append(cost(model,lens[:n]+lens[-2:],tiles,True))
                scenarios.append(cost(model,lens[:n]+lens[n:n+2],tiles,True))
            scenarios.append(cost(model,lens,tiles,True))
        costs.append(dict(uid=r["uid"],scenarios=scenarios))
    require(family==dict(human2=725,animal2=104,animal4=278) and
            (len(original),len(records),totals["eligible"],totals["four"])==(1107,2770,474,1112),
            "denominator")
    # Exercise the submission API using empty values in memory only, never scored.
    first=req.api.submission(rows["test"],original,False)
    cycle=req.api.submission(rows["test"],records,True)
    require(first==[x for x in cycle if x["shift"]==0],"original and cycle disagree")
    ranges={}
    for k in costs[0]["scenarios"][0]:
        aggregate=max if k=="max_length" else sum
        ranges[k]=[aggregate(fn(t[k] for t in x["scenarios"]) for x in costs) for fn in (min,max)]
    result=dict(model=model,revision=REVISIONS[model],transformers=transformers.__version__,
                training_inputs_matched=matched,totals=totals,groups=summarize(group),
                families=family,potential=outcomes,bounds=ranges)
    out.mkdir()
    dump(out/"costs.json",costs)
    dump(out/"budget.json",result)
    dump(out/"seal.json",dict(code=digest(Path(__file__)),plan=digest(PLAN),contracts=CONTRACT,
         source=REVIEW,files={f.name:digest(f) for f in out.iterdir()}))
    print(result,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("model",choices=REVISIONS)
    for k in ("prior","base","run","teacher","models","out"):
        p.add_argument(k,type=Path)
    main(**vars(p.parse_args()))
