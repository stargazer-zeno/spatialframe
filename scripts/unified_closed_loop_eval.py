"""Evaluate frozen shared policies on dev and official questions with separate routing, sensing and grading.

Run with RUN STAGE --split val|test [--name balanced|rl_SEED|ce_SEED].
Endpoint inputs open only after all selected training and development records are sealed.
"""
import argparse
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path
import shutil
import time

import numpy as np
from PIL import Image
from annotation.native_official import rotated, score
from native_answer_rl import BASE, DATA, bounds, native_tool, tools_stage
from unified_closed_loop_train import FIRST_SEED, INIT, PREVIOUS, SUPERVISION, atom, forward, prepared, read, read_jsonl, route_prompt, sha256, start_model, view, write_jsonl

HIST = Path("reports/native_official_endpoint_v1")
UNWEIGHTED = "unweighted"
FIELDS = ("id","image","question","options","image_sha256","category","route","part")


def keyed(rows, key="id"):
    mapping = {r[key]:r for r in rows}
    if len(mapping)!=len(rows):
        raise ValueError("Duplicate "+key)
    return mapping


def prediction(logits):
    if not logits or not np.isfinite(logits).all():
        raise ValueError("Invalid logits")
    return "ABCD"[logits.index(max(logits))]


def weight(run, name):
    directory = PREVIOUS/"formal" if name==UNWEIGHTED else run/name
    model = directory/"adapter"
    assert read(directory/"result.json")["sha"]==sha256(model/"adapter_model.safetensors")
    return model


def models(seeds):
    return [UNWEIGHTED, "balanced", *[f"{a}_{s}" for s in seeds for a in ("rl","ce")]]


def dev_decision(run):
    cfg=prepared(run)
    names=["balanced",f"rl_{FIRST_SEED}",f"ce_{FIRST_SEED}"]
    dev=[read(run/"val"/n/"metrics.json") for n in names]
    a,r,c=[d["scores"]["auto"]["original"]["correct"] for d in dev]
    delta=r-dev[1]["scores"]["direct"]["original"]["correct"]
    seeds=[FIRST_SEED]
    if delta>0 and r>max(a,c):
        seeds.extend(cfg["replication_seeds"])
    result=dict(rl=r,balanced=a,ce=c,tool_net=delta,seeds=seeds,
                metrics={n:sha256(run/"val"/n/"metrics.json") for n in names})
    target=run/"dev_decision.json"
    if target.exists():assert result==read(target)
    else:atom(target,result)
    return seeds


def endpoint_dependencies():
    from annotation import native_official
    from mirrorframe import pipeline_full
    t=native_tool()
    modules=[t,t.human,t.repair,pipeline_full,native_official]
    paths={Path(m.__file__).resolve() for m in modules}
    paths.update([Path("scripts/native_answer_rl.py").resolve(),Path("scripts/eval_native_tool_val.py").resolve(),
                  Path("scripts/unified_native_sft.py").resolve(),Path(t.RESOURCE).resolve(),
                  (BASE/"protocol.json").resolve(),(DATA/"sources.jsonl").resolve(),(SUPERVISION/"sources.jsonl").resolve()])
    return {str(p):sha256(p) for p in sorted(paths)}


def endpoint_freeze(run):
    seeds=dev_decision(run)
    details={}
    for name in models(seeds):
        model=weight(run,name)
        details[name]=dict(weights=sha256(model/"adapter_model.safetensors"))
        if name!=UNWEIGHTED:
            details[name]["dev"]=sha256(run/"val"/name/"metrics.json")
    held=read(SUPERVISION/"manifest.json")["evaluation"]
    base=read(HIST/"protocol.json")
    assert sha256(INIT/"adapter_model.safetensors")==base["bound"][str(INIT/"adapter_model.safetensors")]
    entry=dict(models=details,training=sha256(run/"protocol.json"),decision=sha256(run/"dev_decision.json"),
               evaluator=sha256(__file__),official=held,historical_audit=sha256(HIST/"audit.json"),
               tool_model=read(run/"protocol.json")["model"],seeds=seeds,dependencies=endpoint_dependencies(),
               primary="official original-order accuracy, all 1107; historical exposure; no further selection",
               secondary="all cyclic answer-order rotations correct, route reevaluated every shift")
    target=run/"endpoint_freeze.json"
    if target.exists(): assert read(target)==entry
    else:atom(target,entry)


def check_freeze(run, name=None):
    f=read(run/"endpoint_freeze.json")
    assert f["evaluator"]==sha256(__file__) and f["training"]==sha256(run/"protocol.json")
    assert f["dependencies"]==endpoint_dependencies()
    if name:assert f["models"][name]["weights"]==sha256(weight(run,name)/"adapter_model.safetensors")
    return f


def inputs(run, split):
    if split=="val":
        rows=read_jsonl(PREVIOUS/"dev.jsonl")
        assert len(rows)==556 and sha256(PREVIOUS/"dev.jsonl")==read(PREVIOUS/"protocol.json")["dev"]
    else:
        frozen=check_freeze(run)
        old=read(HIST/"audit.json")
        history=Path(old["run"])
        assert sha256(history/"routes.jsonl")==old["raw_sha256"]["routes"]
        origin=DATA/"test_inputs.jsonl"
        assert frozen["official"][origin.name]==sha256(origin)
        pub=keyed(read_jsonl(origin))
        rows=read_jsonl(history/"routes.jsonl")
        assert len(rows)==len(pub)==1107
        for r in rows:
            assert all(r[k]==v for k,v in pub[r["id"]].items())
    rows=[{k:r[k] for k in FIELDS} for r in rows]
    all_sources=read_jsonl(DATA/"sources.jsonl")
    sources=keyed([r for r in all_sources if r["split"]==split])
    train=read_jsonl(SUPERVISION/"sources.jsonl")
    assert sources.keys()==keyed(rows).keys()
    for k in ("id","source_group","image_sha256"):
        assert not {r[k] for r in train}.intersection(r[k] for r in sources.values())
    for r in rows:assert r["image_sha256"]==sources[r["id"]]["image_sha256"]
    return rows


def route(run,split,name):
    import torch
    if split=="test":check_freeze(run,name)
    rows=inputs(run,split)
    out=run/split/name
    out.mkdir(parents=True,exist_ok=True)
    model,proc=start_model(weight(run,name),FIRST_SEED)
    info=read((PREVIOUS/"formal" if name==UNWEIGHTED else run/name)/"result.json")
    if "probe" in info:
        q=next(r["input"] for r in read_jsonl(PREVIOUS/"train.jsonl")+read_jsonl(run/"hard.jsonl") if r["input"]["id"]==info["probe_id"])
        with torch.inference_mode(): values=forward(model,proc,view(q,False)).tolist()
        assert np.allclose(values,info["probe"],rtol=0,atol=1e-5), "adapter reload probe changed"
    binding=dict(adapter=info["sha"],evaluator=sha256(__file__),raw=sha256(PREVIOUS/"dev.jsonl") if split=="val" else sha256(run/"endpoint_freeze.json"))
    meta=out/"inference_protocol.json"
    if meta.exists():assert read(meta)==binding
    else:atom(meta,binding)
    before=time.monotonic()
    with torch.inference_mode():
        for r in rows:
            dest=out/"routes"/(r["id"]+".json")
            if dest.exists():continue
            assert sha256(r["image"])==r["image_sha256"]
            result=[]
            for s in range(len(r["options"]) if split=="test" else 1):
                x=dict(r,options=rotated(r["options"],s))
                logits=forward(model,proc,route_prompt(x)).tolist()
                ans=forward(model,proc,x).tolist()
                result.append(dict(id=r["id"],shift=s,route=logits,request=prediction(logits)=="B",direct=ans))
            atom(dest,result)
    atom(out/"route_done.json",dict(count=len(rows),seconds_current_session=time.monotonic()-before,binding=binding))


def packet(run):
    frozen=check_freeze(run)
    rows=inputs(run,"test")
    out=run/"test/tools"
    out.mkdir(parents=True,exist_ok=True)
    cfg=read(run/"protocol.json")
    public=[]
    for name in frozen["models"]:assert (run/"test"/name/"route_done.json").exists()
    old=Path(read(HIST/"audit.json")["run"])
    for x in rows:
        k=x["id"]
        if any(any(r["request"] for r in read(run/"test"/name/"routes"/(k+".json"))) for name in frozen["models"]):
            public.append(x)
            c=old/"human_candidates"/(k+".json")
            if x["route"]=="limb_v3" and c.exists():
                rec=read(c)
                assert rec["image_sha256"]==x["image_sha256"] and rec["public_question"]==x["question"] and sha256(rec["sheet"])==rec["sheet_sha256"]
                (out/"human_candidates").mkdir(exist_ok=True)
                shutil.copyfile(c,out/"human_candidates"/c.name)
    if (out/"packet.jsonl").exists():assert public==read_jsonl(out/"packet.jsonl")
    else:write_jsonl(out/"packet.jsonl",public)
    atom(out/"protocol.json",dict(model=cfg["model"],base_url=cfg["base_url"],freeze=sha256(run/"endpoint_freeze.json"),packet=sha256(out/"packet.jsonl")))


def toolview(pool,row):
    ob=read(pool/"results"/(row["id"]+".json"))["observation"]
    if ob["status"]!="ok":
        return None,ob.get("failure","unavailable")
    assert sha256(ob["image"])==ob["proposed_image_sha256"]
    with Image.open(row["image"]) as im:crop=bounds(row,ob,pool,im.size)
    return dict(row,image=ob["image"],crop=crop),None


def finish(run,split,name):
    import torch
    if split=="test":check_freeze(run,name)
    out=run/split/name
    assert read(out/"route_done.json")["binding"]==read(out/"inference_protocol.json")
    pool=PREVIOUS/"diagnostic" if split=="val" else run/"test/tools"
    assert read(pool/"protocol.json")["model"]==read(run/"protocol.json")["model"]
    stored=keyed(read_jsonl(pool/"packet.jsonl"))
    rows=inputs(run,split)
    model=None
    with torch.inference_mode():
        for x in rows:
            k=x["id"]
            dest=out/"responses"/(k+".json")
            if dest.exists():continue
            actions=read(out/"routes"/(k+".json"))
            marked=None
            failure=None
            if any(a["request"] for a in actions):
                assert all(stored[k][f]==x[f] for f in FIELDS)
                marked,failure=toolview(pool,x)
            for a in actions:
                use=a["request"] and marked is not None
                if use and model is None:
                    model,proc=start_model(weight(run,name),FIRST_SEED)
                v=forward(model,proc,dict(marked,options=rotated(x["options"],a["shift"]))).tolist() if use else a["direct"]
                a.update(available=use,failure=failure if a["request"] else None,auto=v,answer=prediction(v))
            atom(dest,actions)
    packed=[a for x in rows for a in read(out/"responses"/(x["id"]+".json"))]
    data=b"".join((json.dumps(p)+"\n").encode() for p in packed)
    (out/"responses.jsonl.gz").write_bytes(gzip.compress(data,mtime=0))


def grade(run,split,name):
    inputs_=inputs(run,split)
    gfile=DATA/(split+"_gold.jsonl")
    expected=read(SUPERVISION/"manifest.json")["evaluation"][gfile.name]
    assert sha256(gfile)==expected
    gold=read_jsonl(gfile)
    src={r["id"]:r["source_group"] for r in read_jsonl(DATA/"sources.jsonl") if r["split"]==split}
    out=run/split/name
    with gzip.open(out/"responses.jsonl.gz","rt") as f:rows=[json.loads(l) for l in f]
    scores={}
    for a in ("auto","direct"):
        pred=[dict(id=r["id"],shift=r["shift"],prediction=prediction(r[a])) for r in rows]
        scores[a]=dict(original=score(gold,[r for r in pred if r["shift"]==0]))
        if split=="test":scores[a]["circular"]=score(gold,pred,circular=True)
    g=keyed(gold)
    groups=defaultdict(Counter)
    for r in rows:
        if r["shift"]:continue
        y=g[r["id"]]["answer"]
        direct=prediction(r["direct"])==y
        auto=prediction(r["auto"])==y
        assert bool(r["request"])==(prediction(r["route"])=="B")
        assert r["available"] or r["auto"]==r["direct"]
        for key in ("all",g[r["id"]]["family"]):
            groups[key].update(total=1,requested=int(r["request"]),available=int(r["available"]),
                               fixed=int(auto and not direct),broken=int(direct and not auto))
    assert scores["auto"]["original"]["correct"]-scores["direct"]["original"]["correct"]==groups["all"]["fixed"]-groups["all"]["broken"]
    atom(out/"metrics.json",dict(scores=scores,groups=groups,questions=len(inputs_),sources=len(set(src.values())),
         rotations=len(rows),raw=sha256(out/"responses.jsonl.gz")))
    return scores


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    p.add_argument("stage",choices=["route","finish","grade","decision","freeze","packet","candidates","api"])
    p.add_argument("--split",choices=["val","test"],default="val")
    p.add_argument("--name",default="balanced")
    args=p.parse_args()
    run=args.run.resolve()
    if args.stage=="freeze":endpoint_freeze(run)
    elif args.stage=="decision":dev_decision(run)
    elif args.stage=="packet":packet(run)
    elif args.stage in ("candidates","api"):
        check_freeze(run)
        pool=run/"test/tools"
        if sha256(pool/"packet.jsonl")!=read(pool/"protocol.json")["packet"]:raise ValueError("packet changed")
        rows=read_jsonl(pool/"packet.jsonl")
        if args.stage=="api" or any(r["route"]=="limb_v3" and not (pool/"human_candidates"/(r["id"]+".json")).exists() for r in rows):
            tools_stage(pool,args.stage)
    else:{"route":route,"finish":finish,"grade":grade}[args.stage](run,args.split,args.name)
