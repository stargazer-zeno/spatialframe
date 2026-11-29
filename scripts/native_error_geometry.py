"""Audit train-only Agent errors against actual paired views and separately recorded machine boxes.

Run with a fresh output directory. Writes per-error bindings, geometry agreement and
paired answer partitions. No reviewer label is supplied to a predictor.
"""
from collections import Counter
from pathlib import Path
import sys
import numpy as np
from PIL import Image
import native_shared_residual as shared

d,t=shared.d,shared.t


def valid(b):
    return isinstance(b,list) and len(b)==4 and np.isfinite(b).all() and 0<=b[0]<b[2]<=1000.01 and 0<=b[1]<b[3]<=1000.01


def compare(item,record):
    if not item["observation"]:return {"geometry":"no_mark"}
    if not record.get("annotation_path"):return {"geometry":"no_reference"}
    path=Path(record["annotation_path"])
    if not path.is_absolute():path=t.C/path
    if not path.is_file():return {"geometry":"reference_file_absent"}
    d.check(d.sha(path)==record["annotation_sha256"],"Changed annotation")
    label=d.load(path).get("label") or {}
    ref=label.get("target_box")
    if label.get("target_visibility")!="visible" or not valid(ref):return {"geometry":"no_visible_reference"}
    src=Path(item["tool_record"])
    d.check(d.sha(src)==item["tool_record_sha256"],"Tool record changed")
    ob=d.load(src)["observation"]
    image=Path(ob["image"])
    d.check(d.sha(image)==item["marked_sha256"],"Marked image changed")
    box=ob.get("tool",{}).get("observations",{}).get("target_box")
    if box is not None:
        with Image.open(item["image"]) as im: width,height=im.size
        box=(np.array(box)*np.array([1000/width,1000/height]*2)).tolist()
        origin=src
    else:
        origin=image.parent.parent/"items"/item["id"]/"normalized_geometry.json"
        if not origin.is_file():return {"geometry":"no_linked_geometry"}
        box=d.load(origin).get("value",{}).get("target_box")
    if not valid(box):return {"geometry":"no_valid_tool_box"}
    a,b=box,ref
    inter=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    area=lambda q:(q[2]-q[0])*(q[3]-q[1])
    iou=inter/(area(a)+area(b)-inter)
    return dict(geometry="disjoint" if iou==0 else "overlap_ge_half" if iou>=.5 else "partial_overlap",iou=iou,
                geometry_path=str(origin),geometry_sha=d.sha(origin),annotation_sha=record["annotation_sha256"])


def run(out):
    out.mkdir(exist_ok=False,parents=True)
    items=t.j.public_rows(t.j.OLD,"train");y=shared.targets(items,"train")
    annotation={r["id"]:r for r in t.read_jsonl(t.REL/"annotations.jsonl")}
    root=Path(d.load(t.J/"resources.json")["run"])
    cache={};summary={}
    for s in shared.SEEDS:
        p=root/str(s)/"train_features.json"
        d.check(d.sha(p)==d.load(p.parent/"chain_freeze.json")["train_features"],"Feature hash")
        records=d.load(p);scores=t.j.score_rows(t.j.OLD,"train",items,s)
        errors=[];agreement=Counter()
        for item,row,values,answer in zip(items,records,scores,y,strict=True):
            k=item["id"];d.check(k==row["id"],"Source mismatch")
            q=t.j.old.question(item,values)
            if row["available"] and q.raw_choice==q.marked_choice and q.raw_choice!=row["agent"]:
                key="fixed" if q.raw_choice==answer else "harmed" if row["agent"]==answer else "both_wrong"
                agreement[key]+=1
            if row["agent"]==answer:continue
            if k not in cache:cache[k]=compare(item,annotation[k])
            has=q.marked is not None
            tag=("both" if q.raw_choice==answer else "mark_only") if has and q.marked_choice==answer else ("raw_only" if q.raw_choice==answer else "neither") if has else ("no_mark_raw_correct" if q.raw_choice==answer else "no_mark_raw_wrong")
            errors.append(dict(id=k,source_group=item["source_group"],category=item["category"],available=row["available"],requested=row["request"],views=tag,**cache[k]))
        d.immutable(out/f"errors_{s}.json",errors)
        summary[s]=dict(n=len(errors),agreement_override=dict(agreement),views=dict(Counter(r["views"] for r in errors)),geometry=dict(Counter(r["geometry"] for r in errors)),mark_only_consumed=sum(r["views"]=="mark_only" and r["available"] for r in errors))
    d.immutable(out/"summary.json",summary)


if __name__=="__main__":
    run(Path(sys.argv[1]))
