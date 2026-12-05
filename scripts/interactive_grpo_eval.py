"""Evaluate frozen paired GRPO chains on the complete native dev and official questions.

Run with RUN after training_freeze.json. First seal the original-view logits and
requested IDs, then evaluate real requested observations. Grading follows both seals.
"""
import csv
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

from interactive_grpo_train import CHAINS,SFT,WEIGHT,base,forward,load_model,observation,put,view
import native_request_official as official


def checked(path,digest):
    assert base.sha(path)==digest, str(path)
    return base.load(path)


def freeze_eval(run):
    training=base.load(run/"training_freeze.json")
    cfg=checked(run/"protocol.json",training["protocol"])
    official_hash=official.frozen_assets()
    items=checked(official.TEST/"items.json",official_hash[official.TEST/"items.json"])
    current=base.load(run/"train.json")
    dev=checked(run/"dev.json",cfg["files"]["dev.json"])
    for key in ("id","image_sha256","source_group"):
        groups=[{r[key] for r in split} for split in (current,dev,items)]
        assert all(groups[i].isdisjoint(groups[j]) for i,j in ((0,1),(0,2),(1,2)))
    assert len(items)==1107 and len(dev)==556
    put(run/"test.json",items)
    bindings={split:base.sha(run/(split+".json")) for split in ("dev","test")}
    digests={"init":WEIGHT}
    for seed in CHAINS:
        for arm in ("ce","grpo"):
            tag=f"{seed}/{arm}"
            digest=training["results"][str(seed)]["arms"][arm]["weight"]
            assert base.sha(run/tag/"adapter/adapter_model.safetensors")==digest
            digests[tag]=digest
    lock=dict(training=base.sha(run/"training_freeze.json"),inputs=bindings,weights=digests,
              evaluator=base.sha(Path(__file__)),trainer=base.sha(Path("scripts/interactive_grpo_train.py")))
    p=run/"eval_lock.json"
    if p.exists():
        assert base.load(p)==lock
    else:
        put(p,lock)
    return lock


def logits(run,split,tag,stage):
    lock=base.load(run/"eval_lock.json")
    assert base.sha(Path(__file__))==lock["evaluator"]
    items=checked(run/(split+".json"),lock["inputs"][split])
    path=run/"eval"/split/tag/stage
    union=None
    if stage=="post":
        union=set(base.load(run/"eval"/split/"requested.json"))
    targets=[r for r in items if union is None or (r["id"] in union and r["observation"])]
    pending=[r for r in targets if not (path/(r["id"]+".json")).exists()]
    if not pending:
        return
    adapter=SFT if tag=="init" else run/tag/"adapter"
    assert base.sha(adapter/"adapter_model.safetensors")==lock["weights"][tag]
    m,p=load_model(adapter,False)
    with torch.inference_mode():
        for i,row in enumerate(pending):
            if stage=="pre":
                assert base.sha(Path(row["image"]))==row["image_sha256"]
                states=["route","direct"]
            else:
                observation(row)
                states=["marked"]
            put(path/(row["id"]+".json"),{s:forward(m,p,view(row,s)).tolist() for s in states})
            if (i+1)%150==0:
                print(split,tag,stage,i+1,len(pending),flush=True)


def decide(raw,ref,choice):
    z=np.asarray(raw,dtype=float)-np.asarray(ref,dtype=float)
    assert np.isfinite(z).all() and 0<=choice<len(z)
    z[choice]+=1.
    return int(np.argmax(z))


def defaults(run,split,seed,items):
    if split=="dev":
        name=f"dev_{seed}.json"
        data=checked(run/name,base.load(run/"protocol.json")["files"][name])
        return {k:dict(route=a,direct=d,asked=b) for k,(a,d,b) in data.items()}
    upstream=CHAINS[seed]
    path=Path("artifacts/runs/request_official_20261205T013243Z_pengxingchen-91")
    # These sealed historical predictions are from public inference before grading.
    rows=checked(path/f"pred_{upstream}.json",base.load(path/"seal.json")[str(upstream)])
    assert [r["id"] for r in rows]==[x["id"] for x in items]
    return {r["id"]:dict(route=int(r["actions"]["Agent"]),direct=r["direct"],asked=r["tool_answer"]) for r in rows}


def route_all(run,split,items):
    out=run/"eval"/split
    union=set()
    for seed in CHAINS:
        parents=defaults(run,split,seed,items)
        records={}
        for x in items:
            key=x["id"]
            parent=parents[key]["route"]
            bits={"init":parent}
            f=base.load(out/"init/pre"/(key+".json"))["route"]
            for arm in ("grpo","ce"):
                raw=base.load(out/str(seed)/arm/"pre"/(key+".json"))["route"]
                bits[arm]=decide(raw,f,parent)
            if any(bits.values()):
                union.add(key)
            records[key]=bits
        put(out/f"routes_{seed}.json",records)
    put(out/"requested.json",sorted(union))


def official_native_scores(x,seed,mode,model_hash,bindings):
    upstream=CHAINS[seed]
    rec=base.load(official.TEST/str(upstream)/mode/(x["id"]+".json"))
    assert rec["weight"]==model_hash and rec["id"]==x["id"]
    assert rec["source"]==bindings[official.TEST/("inputs.json" if mode=="raw" else "items.json")]
    scores=np.asarray(rec["scores"])
    assert scores.shape==(len(x["options"]),len(x["options"])) and np.isfinite(scores).all()
    return scores


def compose(run,split,items):
    out=run/"eval"/split
    union=set(base.load(out/"requested.json"))
    bindings=official.frozen_assets() if split=="test" else {}
    for seed,upstream in CHAINS.items():
        pars=defaults(run,split,seed,items)
        bits=base.load(out/f"routes_{seed}.json")
        if split=="dev":
            native=base.joint.score_rows(base.joint.OLD,"dev",items,upstream)
        else:
            p=official.TEST/f"pred_{upstream}.json"
            model_hash=checked(p,bindings[p])["adapter_sha256"]
        pred=[]
        for i,x in enumerate(items):
            k=x["id"]
            a=pars[k]
            frozen=base.load(out/"init/pre"/(k+".json"))
            fam=x["category"]+str(len(x["options"]))
            if split=="test":
                sft=int(np.argmax(official_native_scores(x,seed,"raw",model_hash,bindings)[0]))
            else:
                sft=int(np.argmax(native[i][0]["direct"]))
            choices={"SFT":sft,"init_direct":a["direct"]}
            requested=k in union
            if requested:
                observation(x)
                if a["asked"] is None:
                    assert split=="test" and not a["route"]
                    if x["observation"]:
                        cached=official_native_scores(x,seed,"marked",model_hash,bindings)
                        a["asked"]=base.public_raw_choice(base.rotations(cached),[base.text_body(t) for t in x["options"]])
                    else:
                        a["asked"]=a["direct"]
            by_reader={}
            for reader in ("init","grpo","ce"):
                if reader=="init":
                    answers=[a["direct"],a["asked"]]
                else:
                    p=out/str(seed)/reader
                    raw=base.load(p/"pre"/(k+".json"))["direct"]
                    direct=decide(raw,frozen["direct"],a["direct"])
                    asked=None
                    if requested:
                        if x["observation"]:
                            mark=base.load(p/"post"/(k+".json"))["marked"]
                            f=base.load(out/"init/post"/(k+".json"))["marked"]
                        else:
                            mark,f=raw,frozen["direct"]
                        asked=decide(mark,f,a["asked"])
                    answers=[direct,asked]
                by_reader[reader]=answers
                choices[reader+"_direct"]=answers[0]
            for name,route,reader in (("Init","init","init"),("GRPO","grpo","grpo"),("CE","ce","ce"),
                                     ("new_route","grpo","init"),("old_route","init","grpo")):
                choices[name]=int(by_reader[reader][bits[k][route]])
            pred.append(dict(id=k,source_group=x["source_group"],family=fam,observation=x["marked_sha256"],
                             routes=bits[k],answers=choices))
        put(out/f"pred_{seed}.json",pred)
    put(out/"seal.json",{s:base.sha(out/f"pred_{s}.json") for s in CHAINS})


def grade(run,split,items):
    out=run/"eval"/split
    seal=base.load(out/"seal.json")
    if split=="test":
        hashes=official.frozen_assets()
        assert base.sha(official.GOLD)==hashes[official.GOLD]
        gold={x["id"]:"ABCD".index(x["answer"]) for x in official.read_jsonl(official.GOLD)}
    else:
        g=base.labels("dev",{x["id"]:len(x["options"]) for x in items})
        gold={k:"ABCD".index(v["answer"]) for k,v in g.items()}
    assert len(gold)==len(items)
    results={}
    deltas={}
    switches=set()
    with (out/"questions.tsv").open("w") as f:
        writer=csv.writer(f,delimiter="\t")
        for seed in CHAINS:
            rows=checked(out/f"pred_{seed}.json",seal[str(seed)])
            assert [r["id"] for r in rows]==[x["id"] for x in items]
            names=list(rows[0]["answers"])
            if seed==next(iter(CHAINS)):
                writer.writerow(["seed","id","family","source_group","gold","init_call","rl_call","ce_call",*names])
            for r in rows:
                writer.writerow([seed,r["id"],r["family"],r["source_group"],gold[r["id"]],*map(r["routes"].get,("init","grpo","ce")),*(r["answers"][n] for n in names)])
            hit={n:np.asarray([int(r["answers"][n]==gold[r["id"]]) for r in rows]) for n in names}
            dif={}
            for top,bottom in (("Init","SFT"),("GRPO","Init"),("GRPO","CE"),("GRPO","old_route"),("new_route","Init"),("GRPO","grpo_direct")):
                key=top+"-"+bottom
                delta=hit[top]-hit[bottom]
                deltas.setdefault(key,[]).append(delta)
                dif[key]=dict(fixed=int((delta>0).sum()),harmed=int((delta<0).sum()),net=int(delta.sum()))
            for r in rows:
                if r["routes"]["grpo"]!=r["routes"]["init"]:
                    switches.add(r["id"])
            counts={}
            for route in ("init","grpo","ce"):
                counts[route]=dict(requests=sum(int(r["routes"][route]) for r in rows),
                    without_standard_mark=sum(int(r["routes"][route] and not r["observation"]) for r in rows),
                    added=sum(int(r["routes"][route] and not r["routes"]["init"]) for r in rows),
                    removed=sum(int(not r["routes"][route] and r["routes"]["init"]) for r in rows))
            results[seed]=dict(n=len(rows),counts={k:int(v.sum()) for k,v in hit.items()},differences=dif,route_counts=counts,
                strata={fam:{k:int(v[[r["family"]==fam for r in rows]].sum()) for k,v in hit.items()} for fam in sorted({r["family"] for r in rows})})
    put(out/"metrics.json",dict(seeds=results,deltas=base._bootstrap(items,{k:np.mean(v,axis=0) for k,v in deltas.items()}),
        unique_route_changes=len(switches),source_groups=len({x["source_group"] for x in items}),physical_new_api_calls=0))


def main(run):
    freeze_eval(run)
    for split in ("dev","test"):
        items=base.load(run/(split+".json"))
        for stage in ("pre","post"):
            for tag in ["init",*(f"{s}/{a}" for s in CHAINS for a in ("grpo","ce"))]:
                subprocess.run([sys.executable,"-u",__file__,str(run),split,tag,stage],check=True)
            if stage=="pre":
                route_all(run,split,items)
        compose(run,split,items)
    for split in ("dev","test"):
        grade(run,split,base.load(run/(split+".json")))
    subprocess.run([sys.executable,"scripts/report_interactive_grpo.py",str(run)],check=True)
    with (run/"final_unittest.log").open("w") as log:
        subprocess.run([sys.executable,"-m","unittest","discover","-s","tests","-v"],
                       stdout=log,stderr=subprocess.STDOUT,check=True)


if __name__=="__main__":
    if len(sys.argv)==2:
        main(Path(sys.argv[1]))
    else:
        logits(Path(sys.argv[1]),*sys.argv[2:])
