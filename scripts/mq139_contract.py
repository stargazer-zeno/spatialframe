"""Freeze official-order requests without model runs or validation/test answers.

python -B scripts/mq139_contract.py DATA PIN GROUP GROUP_PIN MQ16 MQ122 MQ138 NEW
Use historical routes and margins only on 609 whitelisted training images.
"""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from mq8_data import digest,dump,read
from mq61_score import array
from mq72_agent import parse, RULES
from mq79_prepare import parse as direction
from mq77_inputs import seal,load
from mq77_policy import require
import mq139_native as native
import mq139_overlap as overlap

PLAN16 = "e3bbe01d2d0307c23f9c60ea9efbab15f64fdc48291a57727341d92a321593da"
SCHEDULE = "cfb670bb0d3401b7859c1285cfe9abd1643457fd7b1be50382037549db38b073"
VOTES = "6b7d2f1033c504eb37f233dff69412a6686e0f956d757fca9f6d058328cfd05b"
PAID = "102ed32c7d4dd16d359a73233fa095c5c936ec9e4809b6ce0b52de4dab659290"
MODELS = ("q4","q8","iv")


def potential(q,part):
    """Text-only necessary condition for any of G, E, S to override M."""
    if part in ("foot","leg"):
        code = parse(q)
        if code in RULES:
            return "geometry"
        if code == "depth" and direction(q)[1]:
            return "direction"
    return "unchanged"


def unavailable(*args):
    raise native.ObservationUnavailable


def forbidden(*args):
    raise AssertionError("unexpected request")


def contract(r):
    q,opts = r["question"],r["options"]
    part,why = native.scope(q,opts)
    require(not part or r["family"] == "human2", "animal would be routed")
    shifts = [opts[j:]+opts[:j] for j in range(len(opts))]
    for arm in native.ARMS:
        item = native.prepare(q,opts,arm,unavailable if part else forbidden)
        expected = (arm=="D2" and bool(part))
        require(item["kind"] == ("direct" if expected else "native"), "incorrect fallback")
        if part and arm not in ("D1","D2"):
            require(item["reason"]=="unavailable", "no fallback exercised")
        for j,rot in enumerate(shifts):
            jobs = native.requests(item,j,"q4")
            require(len(jobs)==1+int(expected), "unbilled fallback")
            for p,job in enumerate(jobs):
                target = rot[p:]+rot[:p]
                names = [chr(i+65)+v[1:] for i,v in enumerate(target)]
                require(job == dict(question=q,options=names), "visible fields or changed spacing")
    return dict(uid=r["uid"],part=part,reason=why,shifts=len(opts),potential=potential(q,part))


def analyze(rows,schedule,previous,seen):
    subset = [i for i,y in enumerate(schedule) if y["part"]]
    change = [i for i,y in enumerate(schedule) if y["potential"]!="unchanged"]
    n = len(rows)
    def prompts(ids):
        values = [rows[i]["question"] for i in ids]
        return dict(n=len(values),unique=len(set(values)),in_train=sum(q in previous for q in values),
                    in_mq138=sum(q in seen for q in values))
    families = {}
    for family in ("human2","animal2","animal4"):
        ids = [i for i,r in enumerate(rows) if r["family"]==family]
        families[family]=dict(n=len(ids),shifts=sum(schedule[i]["shifts"] for i in ids),
            routes=Counter(schedule[i]["part"] or schedule[i]["reason"] for i in ids))
    return dict(n=n,eligible=len(subset),native=n-len(subset),families=families,
        parts=Counter(schedule[i]["part"] for i in subset),potential=Counter(r["potential"] for r in schedule),
        external_shifts=sum(r["shifts"] for r in schedule),prompts=dict(all=prompts(range(n)),
            supported=prompts(subset),potential=prompts(change)),
        four_body=sum(x["reason"]=="four" and (m:=native.PART.match(r["question"])) is not None
            and m[1].lower() in native.PARTS for x,r in zip(schedule,rows,strict=True)),
        compact=sum(any(v[2]!=" " for v in r["options"]) for r in rows),
        primary_inputs=dict(D1=n,D2=n+len(subset),tool_min=n-len(subset),tool_max=n+len(subset)))


def replay(train, earlier, base, history):
    seal(earlier/"plan",PLAN16)
    index = read(earlier/"plan/index.jsonl")
    info = seal(history/"selected",SCHEDULE)
    roster = array(history/"selected/roster.npz")
    require(info["policy"]==digest(Path(native.policy.__file__)) and
            seal(history/"blind",VOTES)["selected"]==SCHEDULE, "changed historical policy")
    routes = load(history/"selected/routes.json")
    votes = array(history/"blind/votes.npz")
    costs = array(history/"blind/costs.npz")
    seal(base/"paid",PAID)
    packets = {p["i"]:p for p in load(base/"paid/paid.json")}
    np.testing.assert_array_equal(votes["ids"],roster["ids"])
    require(set(costs)==set(routes)==set(votes)-{"ids"} and
            all(v.shape==(609,11) for v in costs.values()), "positional ledger")
    require(len(set(roster["ids"]))==len(roster["ids"])==609, "historical denominator")
    lookup = {r["key"]:r for r in train}
    seen, counts, calls = set(), Counter(), Counter()
    for i,idx in enumerate(roster["ids"]):
        row = lookup[index[idx]["id"]]
        q,opts = row["question"],row["options"]
        part = native.scope(q,opts)[0]
        require(row["sha"]==roster["sha"][i] and part==roster["part"][i], "training binding")
        seen.add(q)
        if routes["Full"][i]["kind"] in native.policy.NEW:
            require(potential(q,part)!="unchanged", "unaccounted intervention")
        for arm in ("M","Full","Max"):
            old = routes[arm][i]
            def replay_route(question,body,method):
                require((question,body,method)==(q,part,arm), "dispatch interface")
                return old
            item = native.prepare(q,opts,arm,replay_route)
            k = item["kind"]
            paid = k in native.policy.PAID
            use = item["use"]
            require(int(costs[arm][i,0])==2*int(paid) and costs[arm][i,6:].tolist()==
                    [use["frame"],use["depth"],int(bool(use["detector"])),use["detector"],len(use["boxes"])],
                    "training cost")
            if paid:
                require(packets[idx]["kind"]==k, "request identity")
            calls[arm] += int(costs[arm][i,0])
            for j,model in enumerate(MODELS):
                jobs = native.requests(item,0,model)
                require(len(jobs)==2*int(paid), "model count")
                if paid and k!="direct":
                    require(all(("order" in u)==(model=="iv") for u in jobs), "explicit-side scope")
                margins = packets[idx]["margins"][j] if paid else None
                answer = native.finish(item,0,margins)
                target = {-1:"A",0:"",1:"B"}[int(votes[arm][i,j])]
                require(answer==target, "archived training vote")
                counts[arm]+=1
    return dict(original_votes=counts,per_model_inputs=calls,photos=len(roster["ids"])),seen


def main(folder,pin,group,group_pin,early,base,history,out):
    rows,_ = overlap.data(folder,pin)
    require(seal(group,group_pin)["data"]==pin, "groups")
    roster = load(group/"groups.json")
    report,seen = replay(rows["train"],early,base,history)
    previous = {r["question"] for r in rows["train"]}
    scheduled, result = {}, {}
    for k,records in rows.items():
        items = [contract(r) for r in records]
        require([x["uid"] for x in items]==[x["uid"] for x in roster[k]], "order")
        scheduled[k] = items
        result[k] = analyze(records,items,previous,seen)
        print(k,result[k])
    test = result["test"]
    require(test["n"]==1107 and test["external_shifts"]==2770 and
            [test["families"][k]["n"] for k in ("human2","animal2","animal4")]==[725,104,278], "population")
    out.mkdir()
    print("training",report)
    dump(out/"requests.json",scheduled)
    dump(out/"contract.json",dict(splits=result,training=report))
    dump(out/"seal.json",dict(data=pin,group=group_pin,decisions=SCHEDULE,training=VOTES,
         code=digest(Path(__file__)),adapter=digest(Path(native.__file__)),
         files={k:digest(out/k) for k in ("requests.json","contract.json")}))


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("folder","pin","group","group_pin","early","base","history","out"):
        cli.add_argument(name,type=str if name in ("pin","group_pin") else Path)
    main(**vars(cli.parse_args()))
