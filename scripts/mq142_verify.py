"""Independently recount MQ142 source collisions, closed groups and question sets.

python -B scripts/mq142_verify.py RUN MQ139 NEW
Saves private source-group flags for future independence checks. Does not
change any split, row, training target, prediction, or benchmark denominator.
"""
import argparse
import re
from collections import defaultdict,Counter
from pathlib import Path
from mq8_data import dump,digest
from mq77_inputs import seal,load
from mq77_policy import require
from mq139_inventory import opaque,legacy
from mq142_cross import GROUPS
from mq142_scope import PROJECTION
from mq142_manifest import PIN

CROSS="b4f18b834568a76117925fc12b5b02a9a6dcaf5b31e99393e1269cd5a726e46f"
BINDINGS="44f6ab5867bd2471b08b5458f6431f732e6454407efe24d99a87eb9554c2f530"


def sliced(records,keys,attr,other,limit):
    """Pigeonhole check: a match must share one of limit+1 disjoint bit slices."""
    hits=set()
    for i in range(limit+1):
        start=i*64//(limit+1)
        end=(i+1)*64//(limit+1)
        mask=((1<<(end-start))-1)<<start
        bins=defaultdict(list)
        for k in keys:
            bins[records[k][attr]&mask].append(k)
        for h in records.keys()-keys:
            value=records[h][other]
            for m in bins.get(value&mask,[]):
                if (value^records[m][attr]).bit_count()<=limit:
                    hits.add((h,m))
    return hits


def recount(records,keys):
    direct=sliced(records,keys,"bits","bits",5)
    ordinary=sliced(records,keys,"basic","basic",4)
    reflected=sliced(records,keys,"mirror","basic",4)|sliced(records,keys,"basic","mirror",4)
    colors=defaultdict(list)
    for k in keys:
        colors[records[k]["pixel"]].append(k)
    exact={(h,k) for h in records.keys()-keys for k in colors.get(records[h]["pixel"],[])}
    return direct|ordinary|reflected|exact,dict(lanczos=len(direct),basic=len(ordinary),
                                              mirror=len(reflected),pixel=len(exact))


def quarantine(prior,pairs,legacy_rows):
    assignments=load(prior/"group/groups.json",GROUPS)
    by_uid={r["uid"]:(s,r) for s,rows in assignments.items() for r in rows}
    flags=defaultdict(set)
    for name,r in legacy_rows.items():
        if r["sha256"] not in {p["mirrorqa"] for p in pairs}:
            continue
        orig=r["legacy_split"]
        s="dev" if orig=="val" else orig
        key=opaque(f"MirrorQA|{s}|"+opaque(name)[:20])
        if key not in by_uid:
            continue
        owner,group=by_uid[key]
        require(s==owner,"group membership")
        require(any(p["mirrorqa"]==r["sha256"] and s in p["current"] for p in pairs),
                "missing active flag")
        for k in ("uid","primary","near","combined"):
            flags[k].add(group[k])
    affected={k:{s:[v["uid"] for v in tab if v[k] in flags[k]] for s,tab in assignments.items()}
              for k in ("uid","primary","near","combined")}
    counts={k:{s:len(r) for s,r in views.items()} for k,views in affected.items()}
    return affected,counts


def bundles(items,names):
    by_image=defaultdict(list)
    for x in items:
        task=x["task_type"]
        number,_,_=x["id"].partition("_")
        path=f"OmniSpatial-train/{task}/{number}.png"
        require(path in names,"question outside directory")
        by_image[path].append(x)
    target=["left","right","can not determine","can not determine"]
    references=[]
    detail=[]
    count=Counter()
    words=Counter()
    for image,group in by_image.items():
        picked=[r for r in group if [s.casefold().strip() for s in r["options"]]==target]
        if not picked:
            continue
        require(len(picked)==1,"multiple side requests per image")
        hand=picked[0]
        first=re.findall(r"\w+",hand["question"].lower())
        require(len(first)>=2 and first[0]=="which" and first[1] in ("hand","foot","leg"),"prefix")
        words[first[1]]+=1
        references.append((hand["task_type"],hand["id"]))
        others=[r["sub_task_type"] for r in group if r!=hand]
        count[" + ".join(sorted(others)) or "alone"]+=1
        detail.append(dict(image=image,task=hand["task_type"],side_id=hand["id"],
                     ids=[r["id"] for r in group]))
    return set(references),detail,dict(questions=len(items),images=len(by_image),parts=words,
          bundles=count,all_rows_in_bundles=sum(len(t["ids"]) for t in detail))


def main(root,prior,out):
    seal(root/"cross",CROSS)
    seal(root/"bindings",BINDINGS)
    seal(root/"omni",PROJECTION)
    records=load(root/"cross/fingerprints.json")
    pairs=load(root/"cross/pairs.json")
    official=legacy()
    keys={v["sha256"] for v in official.values()}
    require(keys<=records.keys() and len(records.keys()-keys)==422,"photo identity")
    hits,tallies=recount(records,keys)
    require(hits=={(p["hico"],p["mirrorqa"]) for p in pairs} and len(hits)==len(pairs),"pairs")
    flags,counts=quarantine(prior,pairs,official)
    ids,links,summary=bundles(load(root/"omni/inputs.json"),load(root/"inventory/members.json",PIN))
    require(ids=={(r["task"],r["id"]) for r in load(root/"bindings/candidate_keys.json")},"scope")
    data=load(root/"bindings/scope.json")
    require(summary["parts"]==data["prefix"] and len(ids)==data["prefix_images"]["distinct"],"prefix")
    report=dict(matches=tallies,affected=counts,omni=summary)
    out.mkdir()
    dump(out/"review.json",report)
    dump(out/"groups.json",flags)
    dump(out/"bundles.json",links)
    dump(out/"seal.json",dict(code=digest(Path(__file__)),projection=PROJECTION,
         cross=CROSS,bindings=BINDINGS,files={k.name:digest(k) for k in out.iterdir()}))
    print(report)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("paths",type=Path,nargs=3)
    main(*p.parse_args().paths)
