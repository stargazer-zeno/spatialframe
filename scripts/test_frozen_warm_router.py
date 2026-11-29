"""Evaluate frozen native SFT/Agent/warm-RL on the historical official test split.

Stages prepare, raw, candidates, api, observe, marked, predict and grade use one
NAS run. Only grade opens test answers after the immutable three-seed prediction freeze.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import gzip
import hashlib
import os
from pathlib import Path
import re
import shutil
import sys

import numpy as np
from PIL import Image
import run_native_joint_evidence as j
from native_chain_scores import SEEDS, load, sha, check, rotations, forward, load_new_model
from eval_native_gain_gate import immutable
from native_answer_rl import bounds, native_tool, tools_stage
from mirrorframe.pipeline_full import atom, digest
from mirrorframe.io import read_jsonl
from predict_frozen_native_router import predict
from report_semantic_gain import _bootstrap

ROOT=Path(__file__).resolve().parents[1]
C=ROOT.parent/"visual-agent-rl-v1"
CACHE=C/"artifacts/runs/unified_loop_20261124T060052Z_pengxingchen-91/test/tools"
OLDER=C/"artifacts/runs/native_endpoint_20261122T094223Z_pengxingchen-91"
DATA=ROOT/"data/annotations/native_official_v3"
REL=ROOT/"data/annotations/native_final_review_v2"
J=ROOT/"reports/native_joint_evidence_v1"
K=ROOT/"reports/native_warm_router_v1"
KEYS=("id","question","options","image","image_sha256","route","part","category")


def prepare(run):
    released=load(REL/"manifest.json")["evaluation"]
    test=DATA/"test_inputs.jsonl"
    check(sha(test)==released[test.name],"Test input hash")
    metadata={r["id"]:r for r in read_jsonl(DATA/"sources.jsonl") if r["split"]=="test"}
    earlier=read_jsonl(REL/"sources.jsonl")+ [r for r in read_jsonl(DATA/"sources.jsonl") if r["split"]=="val"]
    for key in ("id","source_group","image_sha256"):
        check(not ({r[key] for r in earlier}&{r[key] for r in metadata.values()}),"Split overlap")
    with (ROOT/"data/mirrorqa_dedup_v1/dedup_decisions.csv").open() as f:
        domains={r["image"]:r for r in csv.DictReader(f)}
    t=native_tool()
    inputs=[]
    for r in read_jsonl(test):
        key=r["id"];src=metadata[key];meta=domains[Path(r["image"]).name]
        check(sha(r["image"])==src["image_sha256"]==meta["sha256"],"Image identity")
        cat="human" if meta["family"]=="human2" else "animal"
        match=re.search(r'\b(hand|foot|arm|leg|knee|wrist|shoulder|elbow|ankle|eye|ear)\b',r["question"],re.I)
        part=match[1].lower() if match else None
        route="animal" if cat=="animal" else "face_pixel_api" if part in ("eye","ear") else "limb_v3" if part in t.QUERIES else "unsupported"
        inputs.append(dict(r,part=part,route=route,category=cat,source_group=src["source_group"],image_sha256=src["image_sha256"]))
    check(len(inputs)==len(set(r["id"] for r in inputs))==len(metadata)==1107,"Test denominator")
    immutable(run/"inputs.json",inputs)
    cached=load(CACHE/"protocol.json")
    check(sha(CACHE/"packet.jsonl")==cached["packet"] and (cached["model"],cached["base_url"])==("gemini-3.8-flash","https://api.mixrouter.com/v1"),"Different provider")
    hist={r["id"]:r for r in read_jsonl(CACHE/"packet.jsonl")}
    pool=run/"tools";pool.mkdir(exist_ok=True)
    missing=[]
    for r in inputs:
        key=r["id"]
        if key in hist and (CACHE/"results"/(key+".json")).exists():
            check(all(hist[key][f]==r[f] for f in KEYS),"Historical tool input")
        else:
            missing.append({f:r[f] for f in KEYS})
            old=OLDER/"human_candidates"/(key+".json")
            if r["route"]=="limb_v3" and old.is_file():
                ob=load(old)
                check(ob["public_question"]==r["question"] and ob["image_sha256"]==r["image_sha256"] and sha(ob["sheet"])==ob["sheet_sha256"],"Candidate identity")
                immutable(pool/"human_candidates"/old.name,ob)
    from mirrorframe.io import write_jsonl
    if (pool/"packet.jsonl").exists(): check(read_jsonl(pool/"packet.jsonl")==missing,"Packet changed")
    else: write_jsonl(pool/"packet.jsonl",missing)
    immutable(pool/"protocol.json",dict(model=cached["model"],base_url=cached["base_url"],packet=sha(pool/"packet.jsonl")))
    model=load(j.OLD/"protocol.json")["weights"]
    immutable(run/"protocol.json",dict(input=sha(run/"inputs.json"),code=sha(__file__),weights=model,
        gold_expected=released["test_gold.jsonl"],missing=len(missing),cached=len(inputs)-len(missing),
        baseline=sha(J/"study_freeze.json"),routers=load(K/"resources.json")["heads"],seed=list(SEEDS)))


def pool_for(run,k):
    return CACHE if (CACHE/"results"/(k+".json")).is_file() else run/"tools"


def observations(run):
    sys.path.append(str(C/"scripts"))
    import animal_pose_development as pose
    cfg=pose.pilot.checked_config()
    api=pose.core.Api(cfg,run/"blind_pose")
    rows=[];queue=[]
    for r in load(run/"inputs.json"):
        k=r["id"];pool=pool_for(run,k)
        record=pool/"results"/(k+".json");rec=load(record);ob=rec["observation"]
        check(rec["id"]==k and ob["status"] in ("ok","unavailable"),"Missing observation")
        usable=ob["status"]=="ok";crop=None
        if usable:
            with Image.open(r["image"]) as im: crop=list(bounds(r,ob,pool,im.size))
            check(sha(ob["image"])==ob["proposed_image_sha256"],"View binding")
        item=dict(r,observation=ob["image"] if usable else None,marked_sha256=ob.get("proposed_image_sha256") if usable else None,
                  tool_record=str(record),tool_record_sha256=sha(record),crop=crop,failure=ob.get("failure"))
        rows.append(item)
        first=pose.eligible(r);box=None;files={};reason="inapplicable_public_options"
        if first:
            pose.HISTORY=pool
            box,reason,files=pose.history_box(r,r["image_sha256"],cfg,run/"blind_pose")
        image=pose.transport_image(r["image"],run/"blind_pose/transport")[0] if box is not None else None
        queue.append(dict(id=k,image=r["image"],image_sha256=r["image_sha256"],source_group=r["source_group"],
             question_sha256=digest(r["question"]),options=r["options"],target_request=first,box=box,target_status=reason,
             tool_files=files,transport=image,transport_sha256=sha(image) if image else None))
    immutable(run/"items.json",rows)
    unique={r["image_sha256"]:r for r in queue if r["box"] is not None}
    with ThreadPoolExecutor(max_workers=4) as executor:
        result=dict(zip(unique,executor.map(lambda r:pose.ground(r,cfg,api),unique.values()),strict=True))
    check(not api.stop.is_set(),"Blind API circuit open")
    evidence=[]
    for r in queue:
        ob=pose.feature(r,result.get(r["image_sha256"]) if r["box"] is not None else None)
        ob["stage"]="official_test1107"
        evidence.append(ob)
    immutable(run/"evidence.json",evidence)


def score(run,seed,mode):
    import torch
    protocol=load(run/"protocol.json"); weights=protocol["weights"]
    adapter=next(r for r in weights["adapters"] if r["seed"]==seed)
    loc=Path(adapter["adapter"])
    check(sha(loc)==adapter["sha256"] and sha(loc.parent/"adapter_config.json")==adapter["adapter_config_sha256"],"SFT mismatch")
    model,proc,gpu=load_new_model(weights["base"],loc.parent)
    name="inputs.json" if mode=="raw" else "items.json"
    identity=sha(run/name);folder=run/str(seed)/mode;folder.mkdir(parents=True,exist_ok=True)
    with torch.inference_mode():
        for r in load(run/name):
            if mode=="marked" and not r["observation"]:continue
            path=folder/(r["id"]+".json")
            if path.is_file():
                prev=load(path);check(prev["source"]==identity and prev["weight"]==adapter["sha256"] and prev["id"]==r["id"],"Score binding")
                continue
            view=dict(image=r["image"]) if mode=="raw" else dict(image=r["observation"],crop=r["crop"])
            values=[forward(model,proc,dict(view,options=opts,question=r["question"])).tolist() for _,_,opts in rotations(r["options"])]
            immutable(path,dict(id=r["id"],weight=adapter["sha256"],source=identity,scores=values))
    print(mode,seed,len(list(folder.glob("*.json"))),gpu,flush=True)


def predictions(run):
    items=load(run/"items.json")
    public=j.joint.evidence_map(run/"evidence.json",items,"dev",sha(run/"evidence.json"))
    weights=load(J/"study_freeze.json")["assets"]["adapters"]
    for seed in SEEDS:
        qs=[];scores=[]
        for r in items:
            key=r["id"]+".json"
            raw=load(run/str(seed)/"raw"/key)["scores"]
            marked=load(run/str(seed)/"marked"/key)["scores"] if r["observation"] else raw
            values=[dict(shift=s,original_slot=o,direct=raw[s],marked=marked[s]) for s,o,_ in rotations(r["options"])]
            qs.append(j.old.question(r,values));scores.append(values)
        rule=j.old.gate.Policy.from_dict(load(j.OLD/str(seed)/"policy.json"))
        prior=j.old.decisions(items,qs,rule)
        rows=[dict(j.joint.enhance(r,p,v,public[r["id"]]),question=r["question"]) for r,p,v in zip(items,prior,scores,strict=True)]
        result=predict(dict(rows=rows,seed=seed,adapter_sha256=weights[str(seed)]),ROOT/"reports")
        for rec,row in zip(result["rows"],rows,strict=True):rec["single"]=row["single"]
        immutable(run/f"pred_{seed}.json",result)
    immutable(run/"blind.json",{str(s):sha(run/f"pred_{s}.json") for s in SEEDS})


def grade(run):
    seal=load(run/"blind.json")
    check(seal=={str(s):sha(run/f"pred_{s}.json") for s in SEEDS},"Blind freeze mismatch")
    check(sha(DATA/"test_gold.jsonl")==load(run/"protocol.json")["gold_expected"],"Official answer identity")
    items=load(run/"inputs.json")
    gold={r["id"]:r for r in read_jsonl(DATA/"test_gold.jsonl")}
    check(len(items)==len(gold)==1107 and set(gold)=={r["id"] for r in items},"Evaluation denominator")
    y=np.array(["ABCD".index(gold[r["id"]]["answer"]) for r in items])
    summary={};diff={}
    for seed in SEEDS:
        rows=load(run/f"pred_{seed}.json")["rows"]
        check([r["id"] for r in rows]==[r["id"] for r in items],"Prediction IDs")
        hits={k:np.array([r[k] for r in rows])==y for k in ("single","parent","warm","RL","CE")}
        summary[str(seed)]={}
        for category in ("all","human","animal"):
            mask=np.array([category=="all" or r["category"]==category for r in items])
            summary[str(seed)][category]={k:int(sum(v[mask])) for k,v in hits.items()}
        for a,b in (("parent","single"),("RL","parent"),("RL","warm"),("RL","CE")):
            diff.setdefault(a+"-"+b,[]).append(hits[a].astype(int)-hits[b].astype(int))
    ci=_bootstrap(items,{k:np.mean(v,axis=0) for k,v in diff.items()})
    immutable(run/"metrics.json",dict(seeds=summary,paired=ci,n=1107,source_groups=len({r["source_group"] for r in items}),
        stable={k:bool(all(d.sum()>0 for d in v) and ci[k]["ci95_pp"][0]>0) for k,v in diff.items()}))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run",type=Path);cli.add_argument("stage");cli.add_argument("--seed",type=int,choices=SEEDS)
    a=cli.parse_args();run=a.run.resolve();run.mkdir(parents=True,exist_ok=True)
    if a.stage=="prepare":prepare(run)
    elif a.stage in ("raw","marked"):score(run,a.seed,a.stage)
    elif a.stage in ("candidates","api"):
        os.chdir(C);tools_stage(run/"tools",a.stage)
    elif a.stage=="observe":observations(run)
    elif a.stage=="predict":predictions(run)
    elif a.stage=="grade":grade(run)
    else:raise ValueError("Unknown stage")
