"""Audit OmniSpatial training triplets and freeze the MQ143 single-question roster.

python -B scripts/mq143_frames.py MQ142 NEW
Only previously projected inputs. The private group ledger is never a model input.
"""
import argparse
from collections import Counter
from itertools import product
from pathlib import Path
import re

from mq8_data import digest, dump
from mq77_inputs import load, seal
from mq77_policy import require
from mq142_pairing import PROJECTION, CHECKED
from mq142_manifest import PIN, REV

PLAN=Path(__file__).resolve().parents[1]/"reports/mq143_slots/protocol.md"
DIRECTIONS=("front","front-right","right","back-right","back","back-left","left","front-left")
PEOPLE="man|woman|boy|girl|person|baby"
SLOTS=["left","right","can not determine","can not determine"]


def words(s):
    return " ".join(re.findall("[a-z]+",s.casefold()))


def parse(side,camera,ego):
    """Textual consistency only. Return disjoint reasons, not verified identities."""
    s,c,e=map(words,(side,camera,ego))
    holder=re.match(r"which (?:hand|foot) (?:is|does|did|of) (?:the|this|that) ("+PEOPLE+r")\b",s)
    first=re.search(r"\bis the (.+?) (facing|looking)\b",c)
    second=re.match(r"(?:imagine you re|suppose you are in|as|picture yourself as) the "
                    r"(.+?) (?:in this image|s position|in the photo|which way)\b.*? (facing|looking)\b",e)
    require(holder and first and second,"unrecognized phrasing")
    phrase=first[1]
    head=phrase.split()[0]
    if phrase!=second[1]:
        reason="different_phrase"
    elif head not in PEOPLE.split("|"):
        reason="nonhuman_direction"
    elif holder[1]=="person":
        reason="generic_holder"
    elif holder[1]!=head:
        reason="different_head"
    elif len(re.findall(r"\b(?:"+PEOPLE+r")\b",s))!=1:
        reason="multiple_mentions"
    elif " "+phrase+" " not in " "+s+" ":
        reason="modifier_unmatched"
    else:
        reason="bare" if head==phrase else "modified"
    return dict(reason=reason,verbs=first[2]+"_"+second[2],same_phrase=phrase==second[1],
                explicit_camera=bool(re.search(r"\bcamera\b.*\bas (?:the )?front\b",c)),
                explicit_ego=bool(re.search(r"\b(?:camera|front|back|left|right)\b",e)),
                compatible=reason in ("bare","modified"))


def directions(xs):
    require(len(xs)==len(set(xs))==4 and set(xs)<=set(DIRECTIONS),"direction quartet")
    return {DIRECTIONS.index(x) for x in xs}


def transforms(pairs):
    """Count disjoint option sets for every isometry of the eight compass points."""
    require(pairs,"empty contrast")
    rows=[(directions(x),directions(y)) for x,y in pairs]
    misses={}
    for sign,offset in product((1,-1),range(8)):
        label=("r" if sign==1 else "m")+str(offset)
        misses[label]=sum({(sign*d+offset)%8 for d in x}.isdisjoint(y) for x,y in rows)
    return dict(n=len(rows),disjoint=misses,feasible=sum(n==0 for n in misses.values()))


def components(blocks):
    """Connect image indices sharing any exact key. This is not source recovery."""
    parents=list(range(len(blocks)))
    seen={}
    def find(i):
        while parents[i]!=i:
            parents[i]=parents[parents[i]]
            i=parents[i]
        return i
    for i,items in enumerate(blocks):
        require(items,"empty grouping key")
        for k in items:
            j=seen.setdefault(k,i)
            parents[find(i)]=find(j)
    ids=[find(i) for i in range(len(blocks))]
    counts=Counter(ids)
    return ids,dict(groups=len(counts),singletons=sum(n==1 for n in counts.values()),
                    largest=max(counts.values()),histogram=Counter(counts.values()))


def block_stats(images):
    groups={}
    stats={}
    for name in ("image","directory","side","stems","ordered"):
        groups[name],stats[name]=components([r[name] for r in images])
    return groups,stats


def keys(side,others,name,member):
    all_rows=[side,*others]
    return dict(image=[name],directory=[(member["size"],member["crc"])],side=[side["question"]],
                stems=[x["question"] for x in all_rows],
                ordered=[(x["question"],*x["options"]) for x in all_rows])


def main(root,out):
    meta=seal(root/"omni",PROJECTION)
    require(meta["revision"]==REV and meta["members"]==PIN,"archive revision")
    require(seal(root/"checked2",CHECKED)["projection"]==PROJECTION,"bundle identity")
    source=load(root/"omni/inputs.json")
    members=load(root/"inventory/members.json",PIN)
    bundles=load(root/"checked2/bundles.json")
    lookup={(x["task_type"],x["id"]):x for x in source}
    require(len(lookup)==len(source),"composite key collision")
    names={b["image"] for b in bundles}
    require(len(names)==len(bundles),"image collision")
    owners={}
    log=[]
    blocks=[]
    off=[]
    subsets={"all":[],"same_wording":[],"strict_facing":[]}
    for i,b in enumerate(bundles):
        indices=[(b["task"],j) for j in b["ids"]]
        k=b["task"],b["side_id"]
        side=lookup[k]
        other=sorted([lookup[j] for j in indices if j!=k],key=lambda x:x["sub_task_type"])
        require(side["options"]==SLOTS and k in indices and len(other) in (0,2),"side slots")
        for key in indices:
            require(key not in owners and b["image"]==image_key(*key),"member assignment")
            owners[key]=i
        blocks.append(keys(side,other,b["image"],members[b["image"]]))
        record=dict(image=b["image"],index=i)
        if other:
            off.append(i)
            require([x["sub_task_type"] for x in other]==["Allocentric","Egocentric"],"directions")
            z=parse(side["question"],*[x["question"] for x in other])
            record.update(z)
            pair=[x["options"] for x in other]
            subsets["all"].append(pair)
            if z["verbs"] in ("facing_facing","looking_looking"):
                subsets["same_wording"].append(pair)
            if z["compatible"] and z["verbs"]=="facing_facing":
                subsets["strict_facing"].append(pair)
        log.append(record)
    # Preserve original manifest order across and within images. Identify questions
    # for bookkeeping only. The consumer receives no group, task type or neighbor.
    roster=[]
    for row in source:
        key=row["task_type"],row["id"]
        if image_key(*key) in names:
            require(key in owners,"missing co-image question")
            roster.append(dict(uid=len(roster),key=list(key),image=image_key(*key),
                               question=row["question"],options=row["options"]))
    require(len(roster)==len(owners)==451 and len(names)==173 and len(off)==139,"training roster")
    groups,stats=block_stats(blocks)
    for r in log:
        r["groups"]={k:v[r["index"]] for k,v in groups.items()}
    paired=[log[j] for j in off]
    report=dict(questions=len(roster),images=len(names),paired=len(off),
                references=Counter(r["reason"] for r in paired),
                verbs=Counter(r["verbs"] for r in paired),
                compatible=Counter(r["verbs"] for r in paired if r["compatible"]),
                checks={k:sum(r[k] for r in paired) for k in ("same_phrase","explicit_camera","explicit_ego")},
                grouping=stats,paired_grouping=block_stats([blocks[i] for i in off])[1],
                transforms={k:transforms(v) for k,v in subsets.items()})
    out.mkdir()
    dump(out/"roster.json",roster)
    dump(out/"groups.json",log)
    dump(out/"frames.json",report)
    dump(out/"seal.json",dict(code=digest(Path(__file__)),plan=digest(PLAN),checked=CHECKED,
          projection=PROJECTION,files={f.name:digest(f) for f in out.iterdir()}))
    print(report)


def image_key(task,uid):
    return f"OmniSpatial-train/{task}/{uid.split('_')[0]}.png"


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("out",type=Path)
    main(**vars(parser.parse_args()))
