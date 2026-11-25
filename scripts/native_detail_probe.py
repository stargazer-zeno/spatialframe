"""Run the train-only full-image plus target-detail diagnosis: python scripts/native_detail_probe.py RUN.

Uses frozen native question inputs, deployment geometry and three independently trained SFTs.
Stores the composite views, all score rotations, held-source decisions and a paired recount.
"""
import argparse
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from PIL import Image

import run_native_joint_evidence as joint
import native_chain_analysis as chain
from native_chain_scores import SEEDS, check, load, sha, rotations, load_new_model, forward
from eval_native_gain_gate import immutable, labels
from mirrorframe import native_gain_gate as gate
from mirrorframe.pipeline_full import atom, exclusive
from report_semantic_gain import _bootstrap

ROOT = Path(__file__).resolve().parents[1]
PARENT = ROOT / "reports/native_joint_evidence_v1"
ORIGINAL = Path(load(PARENT/"resources.json")["run"])


def fit_panel(canvas, image, left, top, width, height):
    scale = min(width/image.width, height/image.height)
    size = (max(1, round(image.width*scale)), max(1, round(image.height*scale)))
    panel = image.resize(size, Image.Resampling.LANCZOS)
    canvas.paste(panel, (left+(width-size[0])//2, top+(height-size[1])//2))
    return [size[0]/image.width, size[1]/image.height]


def prepare_view(row, path):
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize
    check(sha(row["tool_record"]) == row["tool_record_sha256"], "Tool receipt changed")
    if not row["observation"]:
        return {"status":"unavailable_tool"}
    check(sha(row["image"]) == row["image_sha256"], "Source pixels changed")
    with Image.open(row["image"]) as original:
        im = original.convert("RGB")
    w,h = im.size
    receipt = Path(row["tool_record"])
    if row["route"] == "limb_v3":
        box = load(receipt)["observation"]["tool"]["observations"]["target_box"]
        geometry_sha = row["tool_record_sha256"]
    else:
        geom = receipt.parent.parent/"items"/row["id"]/"normalized_geometry.json"
        rec = load(geom)["value"]
        if rec["target_box"] is None or rec["target_visibility"] != "visible":
            return {"status":"no_visible_target","geometry_sha":sha(geom)}
        box = [v*(w if i%2==0 else h)/1000 for i,v in enumerate(rec["target_box"])]
        geometry_sha = sha(geom)
    x,y,u,v = box
    check(0<=x<u<=w and 0<=y<v<=h,"Invalid visible geometry")
    dx,dy=(u-x)*.35,(v-y)*.35
    window = [max(0,math.floor(x-dx)),max(0,math.floor(y-dy)),
              min(w,math.ceil(u+dx)),min(h,math.ceil(v+dy))]
    detail = im.crop(window)
    canvas = Image.new("RGB",(512,512),(127,127,127))
    if detail.width >= detail.height:
        fit_panel(canvas,im,0,0,512,256)
        sx,sy = fit_panel(canvas,detail,0,256,512,256)
    else:
        fit_panel(canvas,im,0,0,256,512)
        sx,sy = fit_panel(canvas,detail,256,0,256,512)
    cx,cy,cu,cv=row["crop"]
    old_h,old_w=smart_resize(cv-cy,cu-cx,factor=32,min_pixels=65536,max_pixels=262144)
    ratio=math.sqrt((sx*sy)/((old_w/(cu-cx))*(old_h/(cv-cy))))
    temp=path.with_suffix(".tmp")
    canvas.save(temp,format="PNG")
    temp.replace(path)
    return dict(status="ok",geometry_sha=geometry_sha,box=box,window=window,
                linear_zoom=ratio,detail_target_pixels=[(u-x)*sx,(v-y)*sy],
                old_target_pixels=[(u-x)*old_w/(cu-cx),(v-y)*old_h/(cv-cy)],
                image_sha=sha(path))


def inputs():
    return joint.public_rows(joint.OLD,"train")


def score(out, seed):
    import torch
    rows=inputs()
    views=load(out/"views.json")
    weights=load(joint.OLD/"protocol.json")["weights"]
    ident=next(a for a in weights["adapters"] if a["seed"]==seed)
    path=Path(ident["adapter"])
    check(sha(path)==ident["sha256"] and sha(path.parent/"adapter_config.json")==ident["adapter_config_sha256"],"Changed SFT")
    folder=out/str(seed)
    folder.mkdir(exist_ok=True)
    binding=sha(out/"manifest.json")
    model,proc,gpu=load_new_model(weights["base"],path.parent)
    started=time.monotonic()
    count=0
    with torch.inference_mode():
        for row in rows:
            key=row["id"]
            view=views[key]
            if view["status"]!="ok":
                continue
            record=folder/(key+".json")
            if record.exists():
                prev=load(record)
                check(prev["binding"]==binding and prev["seed"]==seed and prev["id"]==key
                      and prev["image_sha"]==view["image_sha"] and len(prev["scores"])==len(row["options"]), "Stale detail score")
                continue
            image=out/"images"/(key+".png")
            check(sha(image)==view["image_sha"],"Changed detail view")
            scores=[forward(model,proc,dict(image=image,question=row["question"],options=opts)).tolist()
                    for _,_,opts in rotations(row["options"])]
            immutable(record,dict(binding=binding,seed=seed,id=key,image_sha=view["image_sha"],scores=scores))
            count+=len(scores)
    atom(folder/"cost.json",dict(gpu=gpu,physical_forwards_this_process=count,seconds=time.monotonic()-started))
    check(sum(1 for r in rows if (folder/(r["id"]+".json")).is_file())==1845,"Incomplete scores")


def analyze(out):
    sha_cache=sha(out/"manifest.json")
    rows=inputs()
    keys=[r["id"] for r in rows]
    views=load(out/"views.json")
    gold=labels("train",{r["id"]:len(r["options"]) for r in rows})
    truth=np.array(["ABCD".index(gold[k]["answer"]) for k in keys])
    available=np.array([views[k]["status"]=="ok" for k in keys])
    by_seed={}
    deltas=[]
    for seed in SEEDS:
        loc=ORIGINAL/str(seed)
        check(sha(loc/"train_features.json")==load(loc/"chain_freeze.json")["train_features"],"Changed parent")
        parents=load(loc/"train_features.json")
        base=np.array([p["agent"] for p in parents])
        detail=base.copy()
        features=[]
        for i,(p,row) in enumerate(zip(parents,rows,strict=True)):
            key=row["id"]
            check(p["id"]==key,"Question order")
            z=np.asarray(p["base_logits"])
            pp=np.exp(z-z.max());pp/=pp.sum()
            if available[i]:
                rec=load(out/str(seed)/(key+".json"))
                check(rec["seed"]==seed and rec["id"]==key and rec["binding"]==sha_cache and rec["image_sha"]==views[key]["image_sha"],"Unbound scores")
                v=gate.rotations(rec["scores"])
                detail[i]=gate.public_raw_choice(v,[chain.evidence.text_body(s) for s in row["options"]])
                pr=v.probs
                features.append([pp[base[i]],pp[detail[i]],pr[detail[i]],pr[base[i]],float(p["matched"]),
                                 float(p["side"] is not None),len(pr),math.log(views[key]["linear_zoom"])])
            else:
                features.append([0.]*8)
        X=np.asarray(features)
        gain=(detail==truth).astype(int)-(base==truth).astype(int)
        action=np.zeros(len(keys),dtype=bool)
        for fit,test in gate.group_folds([r["source_group"] for r in rows],seed=20260920):
            train=fit[gain[fit]!=0]
            rule=gate._fit_rule(X[train],(gain[train]>0).astype(int).tolist())
            if rule:
                for i in test:
                    action[i]=available[i] and detail[i]!=base[i] and rule.probability(X[i])>.5
        result=np.where(action,detail,base)
        delta=(result==truth).astype(int)-(base==truth).astype(int)
        deltas.append(delta)
        by_seed[str(seed)]=dict(parent=int(sum(base==truth)),always_detail=int(sum(detail==truth)),
            possible_corrections=int(sum(gain==1)),forced_harms=int(sum(gain==-1)),selective=int(sum(result==truth)),
            corrected=int(sum(delta==1)),harmed=int(sum(delta==-1)),overrides=int(action.sum()))
        immutable(out/str(seed)/"held_decisions.json",[dict(id=k,parent=int(a),detail=int(b),use_detail=bool(c),answer=int(e))
                  for k,a,b,c,e in zip(keys,base,detail,action,result,strict=True)])
    paired=_bootstrap(rows,{"selective-parent":np.mean(deltas,axis=0)})["selective-parent"]
    ratio=[v["linear_zoom"] for v in views.values() if v["status"]=="ok"]
    immutable(out/"metrics.json",dict(by_seed=by_seed,source_paired=paired,
        magnified=sum(x>1 for x in ratio),median_zoom=float(np.median(ratio)),eligible=len(ratio),
        train_signal=all(d.sum()>0 for d in deltas) and paired["ci95_pp"][0]>0))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run",type=Path)
    cli.add_argument("--seed",type=int,choices=SEEDS)
    args=cli.parse_args()
    out=args.run.resolve()
    if args.seed is not None:
        score(out,args.seed)
    else:
        out.mkdir(exist_ok=True,parents=True)
        with exclusive(out):
            stage="views"
            try:
                rows=inputs()
                (out/"images").mkdir(exist_ok=True)
                views={r["id"]:prepare_view(r,out/"images"/(r["id"]+".png")) for r in rows}
                check(sum(v["status"]=="ok" for v in views.values())==1845,"Visible target inventory differs")
                immutable(out/"views.json",views)
                immutable(out/"manifest.json",dict(source=sha(__file__),input=sha(joint.OLD/"train_public.json"),
                    parents=sha(ORIGINAL/"heads_freeze.json"),weights=sha(joint.OLD/"protocol.json"),
                    views=sha(out/"views.json"),seeds=list(SEEDS),gate="five source folds, L2 C1, threshold 0.5, ties keep",
                    geometry="512x512 original + detail, target margin 35%, layout by target-window aspect"))
                for seed in SEEDS:
                    stage=str(seed)
                    atom(out/"status.json",dict(status="running",stage=stage))
                    subprocess.run([sys.executable,__file__,str(out),"--seed",str(seed)],check=True)
                stage="held_source"
                analyze(out)
                atom(out/"status.json",dict(status="complete",stage=stage))
            except Exception as exc:
                atom(out/"status.json",dict(status="failed",stage=stage,error=repr(exc)))
                raise
