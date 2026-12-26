"""Audit screen order, dual contacts and paired errors using training metadata.

Usage: python -B scripts/mq22_contact.py EXTRACTED MQ16_PLAN NEW.json.
Read only the sealed hand subset's questions and metadata, never its answers.
"""
import argparse
from collections import Counter,defaultdict
import itertools
import json
import math
from pathlib import Path
import re

from mq8_data import checked, digest, dump
from mq22_extract import OLD, hashes, require, REV, PIN

PLAN = {"public.jsonl":"0e0fbecff69a6b2b4efe6a7f5ee537f76a89c218eb9e4d40fdb9afc56a7b1e25",
        "index.jsonl":"920ef96f41eac1d6fab7ef9de1b6b8c1de76ed9be1820185d5ebb5db98b495a5"}
LEVELS = ("formable","any","main","five","clean","balanced_area","strict")


def frames(rows):
    return dict(frames=len(rows),videos=len({r["video"] for r in rows}),
                clips=len({(r["video"],r["clip"]) for r in rows}),
                people=len({r["person"] for r in rows}))


def windows(rows):
    result = {}
    for level in LEVELS:
        counts = [sum(level in t["levels"] for t in r["targets"]) for r in rows]
        sub = [r for r,n in zip(rows,counts) if n]
        both = [r for r,n in zip(rows,counts) if n==2]
        result[level] = dict(**frames(sub),targets=sum(counts),dual=len(both),
                             reversed_frames=sum(r["order"]==1 for r in sub),
                             reversed_dual=sum(r["order"]==1 for r in both))
    return result


def distinct(slots):
    """Hall's condition for a source-disjoint representative in each of four cells."""
    if len(slots)!=4 or not all(slots):
        return False
    return all(len(set().union(*group))>=n for n in (2,3,4)
               for group in itertools.combinations(slots,n))


def cells(rows,pair):
    # Index 2 * anatomical side + ordinal screen position of the queried hand.
    data = defaultdict(lambda:[[] for _ in range(4)])
    for r in rows:
        if r["order"] is None:
            continue
        targets = r["targets"]
        if pair and len(targets)!=2:
            continue
        for t in targets[:1] if pair else targets:
            key = tuple(v["name"] for v in targets) if pair else t["name"]
            side = t["side"]
            ordinal = r["order"] ^ side
            data[key][2*side+ordinal].append(r)
    return data


def support(rows,pair=False):
    table = cells(rows,pair)
    within = set()
    quartets = 0
    complete = set()
    counts = [0]*4
    independent = Counter(video=0,person=0,clip=0)
    dual_order = both_sides = both_screen = 0
    for key,group in table.items():
        a,b,c,d = map(len,group)
        counts = [n+len(g) for n,g in zip(counts,group)]
        dual_order += int(a+d>0 and b+c>0)
        both_sides += int(a+b>0 and c+d>0)
        both_screen += int(a+c>0 and b+d>0)
        if not all(group):
            continue
        complete.add(key)
        quartets += min(a,b,c,d)
        persons = [{r["person"] for r in g} for g in group]
        for p in set.intersection(*persons):
            within.add((key,p))
        for field in independent:
            slots = [{r[field] if field!="clip" else (r["video"],r["clip"]) for r in g} for g in group]
            independent[field] += int(distinct(slots))
    return dict(keys=len(table),totals=counts,both_orders=dual_order,both_hands=both_sides,
                both_screen=both_screen,four=len(complete),different=independent,
                same_person_keys=len({k for k,p in within}),same_person_groups=len(within),
                frame_quartets=quartets)


def argmin(a,b):
    return None if abs(a-b)<=1e-10 else int(a>b)


def locate(hands,objects):
    """Privileged oracle boxes only. No anatomical labels, order or contact fields."""
    a,b = [[math.dist(o,h) for h in hands] for o in objects]
    first = argmin(a[0]+b[1],a[1]+b[0])
    return dict(nearest=[argmin(*a),argmin(*b)],
                assignment=[first,1-first] if first is not None else [None,None])


def labels(rows):
    global_ = Counter()
    by_person = Counter()
    for r in rows:
        for t in r["targets"]:
            global_[t["name"],t["side"]] += 1
            by_person[r["person"],t["name"],t["side"]] += 1

    def vote(person,name):
        counts = [global_[name,k]-by_person[person,name,k] for k in (0,1)]
        return argmin(-counts[0],-counts[1])
    return vote


def geometry(rows):
    counts = Counter()
    people = Counter()
    methods = ("nearest","assignment")
    results = {name:Counter(both_position=0,both_answer=0,both_steps=0,cancelled=0,
                            unanswered=0,position_hits=0,answer_hits=0) for name in methods}
    for row in rows:
        side = [t["side"] for t in row["targets"]]
        order = row["order"]
        require(order in (0,1) and sorted(side)==[0,1],"invalid dual row")
        positions = [s^order for s in side]
        counts["identity"] += int(order==0)
        people[row["person"]] += 1
        pred = locate(row["hands"],[t["point"] for t in row["targets"]])
        for k,values in pred.items():
            s = results[k]
            good = [v==p for v,p in zip(values,positions)]
            answer = [v==y for v,y in zip(values,side)]
            s["position_hits"] += sum(good)
            s["answer_hits"] += sum(answer)
            s["both_position"] += int(all(good))
            s["both_answer"] += int(all(answer))
            s["both_steps"] += int(all(good) and order==0)
            s["cancelled"] += int(all(answer) and order==1 and not any(good))
            s["unanswered"] += values.count(None)
    for s in results.values():
        require(s["both_answer"]==s["both_steps"]+s["cancelled"],"cancellation accounting")
    return dict(**frames(rows),identity=counts["identity"],largest_person=max(people.values(),default=0),
                **results)


def text_only(rows):
    vote = labels(rows)
    hits = []
    undecided = 0
    for r in rows:
        pred = [vote(r["person"],t["name"]) for t in r["targets"]]
        undecided += pred.count(None)
        hits.append([p==t["side"] for p,t in zip(pred,r["targets"])])
    return dict(frames=len(rows),target_hits=sum(sum(x) for x in hits),
                both=sum(map(all,hits)),unanswered=undecided)


def group(rows):
    statuses = Counter(r["status"] for r in rows)
    rejects = Counter()
    for r in rows:
        rejects.update(r.get("rejected",{}))
    usable = [r for r in rows if r.get("targets")]
    dual = [r for r in usable if len(r["targets"])==2]
    non_tied = [r for r in dual if r["order"] is not None]
    def by_order(src):
        return dict(**frames(src),targets=sum(len(r["targets"]) for r in src),
                    ties=sum(r["order"] is None for r in src),
                    reversed=frames([r for r in src if r["order"]==1]),
                    reversed_separated=frames([r for r in src if r["order"]==1 and r["separated"]]))
    return dict(source=frames(rows),statuses=statuses,rejected=rejects,usable=by_order(usable),
                dual=by_order(dual),windows=windows(usable),single_support=support(usable),
                pair_support=support(dual,True),
                separated_pairs=support([r for r in dual if r["separated"]],True),
                geometry=dict(all=geometry(non_tied),usual=geometry([r for r in non_tied if r["order"]==0]),
                              reversed=geometry([r for r in non_tied if r["order"]==1])),
                name_vote=text_only(non_tied))


def vocabulary(rows,pair,complete,independent):
    words = set()
    for key,group in cells(rows,pair).items():
        if complete and not all(group):
            continue
        if independent and not distinct([{r["person"] for r in g} for g in group]):
            continue
        for name in key if pair else [key]:
            parts = tuple(re.findall(r"[a-z0-9]+",name.casefold()))
            if not parts or set(parts)&{"hand","hands","glove","gloves","left","right","other","unknown"}:
                continue
            words.add(parts)
    return words


def overlap(questions,words):
    groups = defaultdict(list)
    found = set()
    sizes = {len(t) for t in words}
    for q in questions:
        tokens = re.findall(r"[a-z0-9]+",q.casefold())
        hits = {tuple(tokens[i:i+k]) for k in sizes for i in range(len(tokens)-k+1)} & words
        found.update(hits)
        sets = {"all"}
        if set(tokens)&{"touch","touches","touched","touching","contact"}:
            sets.add("touch")
        if set(tokens)&{"hold","holds","held","holding"}:
            sets.add("hold")
        for k in sets:
            groups[k].append(q)
            if hits:
                groups[k+"_match"].append(q)
    def sizes_for(k):
        return dict(n=len(groups[k]),unique=len(set(groups[k])))
    return dict(vocabulary=len(words),matched_names=len(found),
                groups={k:sizes_for(k) for k in ("all","touch","hold","all_match","touch_match","hold_match")})


def mirror(plan,rows):
    seal = json.loads((plan/"seal.json").read_bytes())
    require(seal["files"]==PLAN,"different training plan")
    public,index = [checked(plan,k,"seal.json") for k in PLAN]
    questions = [q["question"] for q,i in zip(public,index) if i["part"]=="hand"]
    require(len(questions)==324 and len(public)==len(index)==1072,"MirrorQA count")
    return {k:overlap(questions,vocabulary(rows,*flags)) for k,flags in
            {"any":(False,False,False),"dual":(True,False,False),
             "name_four":(False,True,False),"pair_four":(True,True,False),
             "pair_people":(True,True,True)}.items()}


def verify(folder):
    seal = json.loads((folder/"seal.json").read_bytes())
    require(seal["manifest"]==PIN and seal["revision"]==REV and not seal["old_only"]
            and seal["code"]==hashes(),"wrong extraction")
    rows = checked(folder,"rows.jsonl","seal.json")
    require(len(seal["counts"])==115 and Counter(r["video"]+".json" for r in rows)==seal["counts"],
            "training video list")
    return rows,seal


def audit(folder,plan):
    data,seal = verify(folder)
    prior = group([r for r in data if r["video"] in OLD])
    require(prior["source"]["frames"]==164 and prior["windows"]["formable"]["targets"]==42
            and prior["windows"]["formable"]["dual"]==15,"earlier audit mismatch")
    prev = json.loads(Path("reports/mirrorqa_frames/visor.json").read_bytes())["all"]
    for level,values in prior["windows"].items():
        other = prev[level]
        require(all(values[k]==other[j] for k,j in (("frames","frames"),("targets","records"),
                    ("dual","double_frames"),("people","people"),("clips","clips"))),"MQ12 overlap")
    total = group(data)
    usable = [r for r in data if r.get("targets")]
    independent = total["pair_support"]["different"]["person"]
    return dict(source=PIN,rows=seal["files"]["rows.jsonl"],code=hashes(),
                analysis=digest(Path(__file__)),mirror_plan=PLAN,prior=prior,
                added=group([r for r in data if r["video"] not in OLD]),total=total,
                mirror=mirror(plan,usable),distinct_people_pair_support=bool(independent))


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("folder","plan","out"):
        cli.add_argument(key,type=Path)
    args = cli.parse_args()
    result = audit(args.folder,args.plan)
    dump(args.out,result)
    for k in ("source","dual","pair_support"):
        print(k,result["total"][k])
