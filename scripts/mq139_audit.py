"""Independent recount from frozen input-only artifacts for the MQ139 handoff.

python -B scripts/mq139_audit.py DATA GROUP CONTRACT CONTRACT_PIN NEW_JSON
Rebuild the graph with breadth-first search, check shifts and report support bounds.
No answers or model predictions are used or produced.
"""
import argparse
from collections import Counter,defaultdict
from itertools import combinations
from pathlib import Path
import re
from mq8_data import digest,dump,read
from mq77_inputs import load,seal
from mq77_policy import require
from mq72_agent import parse as action,RULES
from mq79_prepare import parse as axis
import mq139_native as api
import mq139_contract as contract
import mq139_overlap as overlap
import mq139_inventory as inv


def candidate_pairs(images):
    # At most 5 differing bits must leave a common block in a 6-block partition.
    bins = defaultdict(set)
    by_pixel = defaultdict(set)
    matched = set()
    for h,p in images.items():
        neighbors = set(by_pixel[p["pixel"]])
        by_pixel[p["pixel"]].add(h)
        for attr in ("bits","basic","mirror"):
            for slot in range(6):
                key = (attr=="bits",slot,(p[attr]>>(11*slot))&2047)
                neighbors.update(bins[key])
                bins[key].add(h)
        for k in neighbors-{h}:
            q = images[k]
            def diff(a,b):
                return bin(p[a]^q[b]).count("1")
            d = diff("bits","bits")
            u = diff("basic","basic")
            v = min(diff("basic","mirror"),diff("mirror","basic"))
            if d<6 or u<5 or v<5 or p["pixel"]==q["pixel"]:
                matched.add((*sorted((h,k)),d,u,v))
    return matched


def graph(rows,edges,with_text):
    linked = defaultdict(set)
    first = {}
    for r in rows:
        h = r["sha"]
        for key in (("source","pixel","question") if with_text else ("source","pixel")):
            k = first.setdefault((key,r[key]),h)
            linked[h].add(k)
            linked[k].add(h)
    for h,k,*_ in edges:
        linked[h].add(k)
        linked[k].add(h)
    group = {}
    for h in sorted(linked):
        if h in group:
            continue
        todo = [h]
        group[h] = h
        for k in todo:
            for neighbor in linked[k]:
                if neighbor not in group:
                    group[neighbor] = h
                    todo.append(neighbor)
    return group


def conditions(q,opts):
    if len(opts)!=2 or tuple(t[2:].strip() for t in opts)!=("Left","Right"):
        return None,"unchanged"
    match = re.match(r"which (hand|leg|foot)\b",q,re.I)
    if not match or re.search(r"\b(?:left|right)\b",q,re.I):
        return None,"unchanged"
    part = match[1].lower()
    if q.lower().split()[1]!=part or (part!="hand" and not re.fullmatch(
            r"which (?:leg|foot) [^\n\r?]+\?",q.strip(),re.I)):
        return None,"unchanged"
    if part!="hand":
        code = action(q)
        if code in RULES:
            return part,"geometry"
        if code=="depth" and axis(q)[1]!=0:
            return part,"direction"
    return part,"unchanged"


def run(folder,group,schedule,pin,target):
    seal_c = seal(schedule,pin)
    require(seal_c["adapter"]==digest(Path(api.__file__)) and seal_c["code"]==digest(Path(contract.__file__)),
            "adapter code")
    seal_g = seal(group,seal_c["group"])
    require(seal_g["data"]==seal_c["data"] and seal_g["code"]==digest(Path(overlap.__file__)), "group code")
    info = seal(folder,seal_c["data"])
    require(info["plan"]==digest(inv.PLAN) and info["code"]==digest(Path(inv.__file__)), "audit plan")
    rows = load(folder/"links.json")
    images = {r["sha"]:r for r in read(folder/"images.jsonl")}
    groups = load(group/"groups.json")
    summary = load(group/"overlap.json")
    records = load(schedule/"requests.json")
    table = load(schedule/"contract.json")["splits"]
    all_rows = [r for split in rows.values() for r in split]
    for r in all_rows:
        r["pixel"] = images[r["sha"]]["pixel"]
    hits = candidate_pairs(images)
    saved = load(group/"edges.json")
    require(len(hits)==len(saved) and hits=={(*sorted((p["a"],p["b"])),p["lanczos"],p["ordinary"],
            p["mirror"]) for p in saved}, "candidate recount")
    for name,edges,text in [("primary",[],False),("near",hits,False),("wording",[],True),("combined",hits,True)]:
        roots = graph(all_rows,edges,text)
        for s,batch in rows.items():
            expect = [roots[r["sha"]] for r in batch]
            require([e[name] for e in groups[s]]==expect and
                    len(set(expect))==summary["within"][s]["distinct"][name],"group assignments")
    for s,t in combinations(inv.COUNTS,2):
        for k in ("source","legacy","sha","pixel","question"):
            l,r = [Counter(x[k] for x in rows[j]) for j in (s,t)]
            val = summary["overlap"][s+"_"+t][k]
            shared = set(l).intersection(r)
            require(val==dict(unique=len(shared),first=sum(l[i] for i in shared),second=sum(r[i] for i in shared)),
                    "overlap discrepancy")
    known = {r["question"] for s in ("train","dev") for r in rows[s]}
    subgroups = defaultdict(Counter)
    shifts = {}
    for s,batch in rows.items():
        counts = Counter()
        rotations = set()
        for x,m,g in zip(batch,records[s],groups[s],strict=True):
            q,opts = x["question"],x["options"]
            part,possible = conditions(q,opts)
            require(x["uid"]==g["uid"]==m["uid"] and m["shifts"]==len(opts) and
                    m["part"]==part and possible==m["potential"], "row routing")
            counts[possible]+=1
            if s=="test":
                for scope in ("all",part or "fallback",possible):
                    subgroups[scope]["n"]+=1
                    subgroups[scope]["seen_text"]+=int(q in known)
                    subgroups[scope]["unmatched_text"]+=int(q not in known)
            for j in range(len(opts)):
                rotations.add((x["key"],j))
                trial = api.options_at(dict(options=opts),j)
                for k,v in enumerate(opts):
                    require(trial[(k-j)%len(opts)][1:]==v[1:], "cyclic content")
        shifts[s] = len(rotations)
        require(len(rotations)==table[s]["external_shifts"] and counts==table[s]["potential"], "counts")
    test = rows["test"]
    primary = Counter(v["primary"] for v in groups["test"])
    families = Counter(len(u["options"]) for u in test)
    require(families=={2:829,4:278} and subgroups["all"]["seen_text"]==
            summary["overlap"]["train_dev_to_test"]["question"]["second"],"test denominator")
    result = dict(boundaries=subgroups,rotations=shifts,verified_rows=len(all_rows),near_edges=len(hits),
                  primary_group_sizes=Counter(primary.values()),checked_groups=4*len(all_rows),
                  minimum_net_for_three_points=(3*len(test)+99)//100)
    dump(target,result)
    print(result)


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("folder","group","schedule","pin","target"):
        cli.add_argument(name,type=str if name=="pin" else Path)
    run(**vars(cli.parse_args()))
