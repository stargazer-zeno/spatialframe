"""Check native question compatibility without labels, training or prompt changes.

python -B scripts/mq142_scope.py PROJECTION INVENTORY MQ139 EGO_METADATA NEW
Preserve question types, nonempty choice counts and all official option slots.
Only aggregate counts are meant for publication.
"""
import argparse
from collections import Counter,defaultdict
from pathlib import Path
import re

from mq8_data import digest,dump
from mq77_inputs import load,seal
from mq77_policy import require
import mq139_native as api
from mq139_contract import potential
from mq142_manifest import PIN,REV

PROJECTION="412ec1ebd1055c8fd4412f175f1d9efb7c2dbbe108e19e8dda35ff8bd329ee37"
PRIOR="3209a1b834ef4d3ba8ef7108a55375ecef6da379fb43655f08a6be0828ef4ec0"
EGO_REV="9389a47fb86e04d2c4f00e11dab57f45fce37fa1"
PART=re.compile(r"^which (hand|foot|leg)\b",re.I)
MENTION=re.compile(r"\b(hand|hands|foot|feet|leg|legs)\b",re.I)


def screen(q,options):
    require(isinstance(options,list) and len(options)==4 and all(isinstance(v,str) for v in options),
            "four native slots")
    strings=isinstance(q,str)
    require(strings or isinstance(q,list) and all(isinstance(s,str) for s in q),"unhandled prompt type")
    live=[v.strip().lower() for v in options if v.strip()]
    start=PART.match(q) if strings else None
    if not strings:
        why="non_string"
    elif not q.strip() or len(live)<4:
        why="empty_field"
    else:
        # The release evaluator prefixes every slot, including duplicates.
        marked=[chr(65+i)+". "+o for i,o in enumerate(options)]
        _,why=api.scope(q,marked)
    return dict(reason=why,n=len(live),prefix=start[1].lower() if start else None,
                mention=bool(strings and MENTION.search(q)),lr=sorted(live)==["left","right"],
                repeated=live==["left","right","can not determine","can not determine"],
                explicit=bool(strings and api.SIDE.search(q)))


def ego(info):
    require(info["id"]=="PerceptronAI/EgoHome" and info["sha"]==EGO_REV and
            info["cardData"]["license"]=="cc-by-nc-4.0","EgoHome revision")
    files=[x["rfilename"] for x in info["siblings"] if x["rfilename"].endswith(".mp4")]
    ids=[re.fullmatch(r"data/test/([a-f0-9]{12})_([0-9]+)\.mp4",name) for name in files]
    require(all(ids) and len(files)==len(set(files)),"clip naming")
    sizes=Counter(m[1] for m in ids)
    return dict(revision=EGO_REV,video_files=len(ids),prefixes=len(sizes),
                clips_per_prefix=Counter(sizes.values()),largest=max(sizes.values()))


def main(source,inventory,prior,egopath,out):
    info=seal(source,PROJECTION)
    require(info["revision"]==REV and info["members"]==PIN,"projection version")
    rows=load(source/"inputs.json")
    members=load(inventory/"members.json",PIN)
    seal(prior/"data",PRIOR)
    mirror=load(prior/"data/links.json")
    history={k:{r["question"] for r in v} for k,v in mirror.items()}
    names={k:(v["size"],v["crc"]) for k,v in members.items()
           if k.startswith("OmniSpatial-train/") and k.endswith(".png")}
    groups=defaultdict(list)
    for name,key in names.items():
        groups[key].append(name)
    tasks=Counter()
    seen=set()
    all_refs=Counter()
    scoped_refs=Counter()
    counts=Counter()
    overlap=Counter()
    scoped_overlap=Counter()
    prefix,strict,width,sub,axes=Counter(),Counter(),Counter(),Counter(),Counter()
    details=[]
    for r in rows:
        require(set(r)=={"id","question","options","task_type","sub_task_type"},"fields")
        task=r["task_type"]
        uid=(task,r["id"])
        require(uid not in seen and re.fullmatch(r"\d+_\d+",r["id"]),"composite ID")
        seen.add(uid)
        name=f"OmniSpatial-train/{task}/{r['id'].split('_')[0]}.png"
        require(name in names,"missing image")
        tasks[task]+=1
        all_refs[name]+=1
        q=r["question"]
        z=screen(q,r["options"])
        strict[z["reason"]]+=1
        width[z["n"]]+=1
        counts["mentions"]+=int(z["mention"])
        counts["lr_only"]+=int(z["lr"])
        counts["repeated_unknown"]+=int(z["repeated"])
        for k,h in history.items():
            if isinstance(q,str) and q in h:
                overlap[k]+=1
        if not z["prefix"]:
            continue
        prefix[z["prefix"]]+=1
        sub[task+"/"+r["sub_task_type"]]+=1
        scoped_refs[name]+=1
        counts["prefix_explicit"]+=int(z["explicit"])
        counts["prefix_two"]+=int(z["lr"])
        counts["prefix_repeated"]+=int(z["repeated"])
        axes[potential(q,z["prefix"])]+=1
        for k,h in history.items():
            if q in h:
                scoped_overlap[k]+=1
        details.append(dict(task=task,id=r["id"],image=name,part=z["prefix"],reason=z["reason"]))
    def summary(refs):
        return dict(distinct=len(refs),keys=len({names[k] for k in refs}),
            reused=sum(n>1 for n in refs.values()),referenced_elsewhere=sum(all_refs[k]>refs[k] for k in refs),
            same_crc_other_name=sum(len(groups[names[k]])>1 for k in refs))
    report=dict(omni_revision=REV,records=len(rows),ids_alone=len({r["id"] for r in rows}),
        categories=tasks,strict=strict,eligible=strict["eligible"],nonempty=width,inventory=len(names),
        all_images=summary(all_refs),prefix_images=summary(scoped_refs),prefix=prefix,prefix_tasks=sub,
        textual_potential=axes,counts=counts,exact_text={s:overlap[s] for s in history},
        exact_prefix_text={s:scoped_overlap[s] for s in history},ego=ego(load(egopath)))
    out.mkdir()
    dump(out/"scope.json",report)
    dump(out/"candidate_keys.json",details)
    dump(out/"seal.json",dict(code=digest(Path(__file__)),projection=PROJECTION,prior=PRIOR,
                   metadata=digest(egopath),files={k.name:digest(k) for k in out.iterdir()}))
    print(report)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("paths",type=Path,nargs=5)
    main(*p.parse_args().paths)
