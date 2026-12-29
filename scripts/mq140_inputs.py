"""Bind the MQ140 training roster without labels. Record unsupported and missing views.

python -B scripts/mq140_inputs.py MQ139 MQ138 MQ16 MQ8 NEW
The private queue is a capture plan, never a set of pseudo-predictions.
"""
import argparse
from collections import Counter
from pathlib import Path

from mq8_data import checked,digest,dump
from mq23_transfer import verify,PREDICTIONS
from mq61_score import array
from mq77_inputs import load,seal
from mq77_policy import require
from mq139_contract import SCHEDULE,PLAN16
import mq139_native as api
import mq140_runtime as runtime

PLAN = Path("reports/mq140_replay/protocol.md")
DATA = "3209a1b834ef4d3ba8ef7108a55375ecef6da379fb43655f08a6be0828ef4ec0"
CONTRACT = "708d4138f9420891e1bc77241e6b9f4f2714617121c1d9d97caf1956f276339c"
MODELS = ("q4","q8","iv")


def source():
    return dict(plan=digest(PLAN),adapter=digest(Path(api.__file__)),runtime=digest(Path(runtime.__file__)),
                code=digest(Path(__file__)),selected=SCHEDULE,data=DATA,contract=CONTRACT)


def bound(folder,pin):
    info = seal(folder,pin)
    require(info["source"]==source(),"roster version")
    return load(folder/"rows.json")


def main(native,history,early,teacher,out):
    require(seal(native/"contracts",CONTRACT)["data"]==DATA,"public sources")
    seal(native/"data",DATA)
    train = load(native/"data/links.json")["train"]
    prior = load(native/"contracts/requests.json")["train"]
    require(seal(history/"selected",SCHEDULE)["policy"]==digest(Path(api.policy.__file__)),"policy")
    selected = array(history/"selected/roster.npz")
    seal(early/"plan",PLAN16)
    public,index = (checked(early/"plan",k+".jsonl","seal.json") for k in ("public","index"))
    cross = {index[i]["id"]:(int(i),h) for i,h in zip(selected["ids"],selected["sha"],strict=True)}
    verify(teacher,PREDICTIONS)
    extra = {r["id"]:r for r in checked(teacher,"public.jsonl","inputs.seal.json") if r["id"] not in cross}
    require(len(cross)==609 and len(extra)==24 and len(train)==len({x["uid"] for x in train})==2247,"roster")
    coverage,missing,queue = Counter(),Counter(),[]
    for r,x in zip(train,prior,strict=True):
        part,why = api.scope(r["question"],r["options"])
        require((r["uid"],part,why)==(x["uid"],x["part"],x["reason"]),"scope")
        key = r["key"]
        r.update(part=part,reason=why,block="pending")
        if key in cross:
            i,h = cross[key]
            require(h==r["sha"]==public[i]["sha"] and part==index[i]["part"] and
                    all(public[i][k]==r[k] for k in ("question","options")), "core identity")
            r.update(i=i,block="common")
        elif key in extra:
            require(why=="side" and all(r[k]==extra[key][k] for k in ("sha","question","options")),
                    "outside-domain input")
            r["block"]="side"
        coverage[r["block"]]+=1
        if r["block"]!="common":
            category = part or ("explicit_side" if why=="side" else r["family"])
            missing[category]+=1
            queue.append(dict(uid=r["uid"],need_pose=bool(part),models=["iv"] if key in extra else list(MODELS),
                              shifts=len(r["options"]),category=category))
    require(coverage==dict(common=609,side=24,pending=1614),"archive coverage")
    budget = {}
    for m in MODELS:
        jobs = [j for j in queue if m in j["models"]]
        budget[m] = dict(questions=len(jobs),direct_orders=sum(j["shifts"] for j in jobs),
                         missing_pose=sum(j["need_pose"] for j in jobs))
    out.mkdir()
    dump(out/"rows.json",train)
    dump(out/"queue.json",queue)
    dump(out/"coverage.json",dict(blocks=coverage,missing_any=missing,per_model=budget))
    dump(out/"seal.json",dict(source=source(),files={k:digest(out/k) for k in
         ("rows.json","queue.json","coverage.json")}))
    print(coverage,missing,budget,digest(out/"seal.json"))


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("paths",nargs=5,type=Path)
    main(*p.parse_args().paths)
