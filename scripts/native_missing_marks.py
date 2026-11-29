"""Audit unavailable observations on the full training split. Run with a fresh output directory.

Inventory original failure receipts, replay pixel validation, and search NAS training
result directories by official item id. Never expose answer labels to tool generation.
"""
from copy import deepcopy
from collections import Counter
from pathlib import Path
import sys

import native_shared_residual as shared
from mirrorframe.annotation_transport import transport_image

d,t=shared.d,shared.t


def classify(value,width,height,repair):
    try:
        repair.pixels_to_normalized(value,width,height)
    except (AssertionError,TypeError,KeyError,ValueError):
        pass
    else:return "replay_valid"
    if value.get("coordinate_space")!="pixel" or value.get("image_size")!=[width,height]:
        return "dimensions_or_space"
    def outside(seq):
        return isinstance(seq,list) and len(seq) in (2,4) and all(isinstance(v,(int,float)) for v in seq) and any(not 0<=v<=bound for v,bound in zip(seq,[width,height]*2))
    if outside(value.get("target_box")):return "target_outside"
    if outside(value.get("owner_box")):return "owner_outside"
    if any(outside(s) for s in (value.get("evidence_boxes") or [])+(value.get("points") or [])):return "auxiliary_outside"
    return "other_schema"


def run(out):
    out.mkdir(parents=True,exist_ok=False)
    items=t.j.public_rows(t.j.OLD,"train")
    base=Path(d.load(t.J/"resources.json")["run"])
    seed_rows={}
    for seed in shared.SEEDS:
        path=base/str(seed)/"train_features.json"
        d.check(d.sha(path)==d.load(path.parent/"chain_freeze.json")["train_features"],"Changed training features")
        rr=d.load(path);d.check([i["id"] for i in items]==[r["id"] for r in rr],"Wrong order")
        seed_rows[seed]=rr
    gold=shared.targets(items,"train"); repair=t.native_tool().repair
    missing=[];root=t.C/"artifacts/runs"
    pools=set(p for pattern in ("*/results","*/train/results","*/train/tools/results") for p in root.glob(pattern) if p.is_dir())
    ids={r["id"] for r in items if not r["observation"]}
    alt={}
    for pool in sorted(pools):
        for k in ids.intersection(p.stem for p in pool.glob("*.json")):
            alt.setdefault(k,[]).append(pool/(k+".json"))
    for i,item in enumerate(items):
        if item["observation"]:continue
        k=item["id"];src=Path(item["tool_record"]);d.check(d.sha(src)==item["tool_record_sha256"],"Receipt hash")
        record=d.load(src)
        d.check(record["id"]==k and record["observation"]["status"]=="unavailable","Receipt mismatch")
        failure=item["failure"];group=src.parent.parent
        r=dict(id=k,route=item["route"],failure=failure,receipt_sha=item["tool_record_sha256"],errors=[s for s in shared.SEEDS if seed_rows[s][i]["agent"]!=gold[i]])
        if failure.startswith("invalid_geometry"):
            name="pixel_geometry" if item["route"]=="animal" else "face_geometry"
            receipt=group/"items"/k/(name+".json")
            _,width,height=transport_image(item["image"],out/"transport")
            value=d.load(receipt)["value"]
            r.update(detail=classify(value,width,height,repair),pixel_receipt_sha=d.sha(receipt))
            if r["detail"]=="auxiliary_outside":
                v=deepcopy(value)
                for field in ("points","evidence_boxes"):
                    v[field]=[coords for coords in v[field] if all(0<=a<=b for a,b in zip(coords,[width,height]*2))]
                d.check(all(v[k]==value[k] for k in ("target_box","owner_box","target_visibility")),"Core geometry changed")
                try:
                    normalized=repair.pixels_to_normalized(v,width,height)
                except (AssertionError,TypeError,KeyError,ValueError):
                    r["candidate"]="still_invalid"
                else:
                    dest=out/"candidates"/(k+".png")
                    dest.parent.mkdir(exist_ok=True)
                    repair.old.draw_view(item["image"],normalized,dest)
                    r.update(candidate="awaiting_visual_audit",view_sha=d.sha(dest),view=str(dest))

        successes=[]
        for path in alt.get(k,[]):
            if path==src:continue
            val=d.load(path);ob=val.get("observation") or {}
            if isinstance(ob,dict) and ob.get("status")=="ok":successes.append(str(path))
        r["alternate_ok_candidates"]=successes
        r["alternate_same_model"]=[p for p in successes if d.load(Path(p).parent.parent/"protocol.json").get("model")==d.load(group/"protocol.json").get("model")]
        missing.append(r)
    d.immutable(out/"rows.json",missing)
    grouped={}
    for r in missing:
        entry=grouped.setdefault(r["failure"],[0]*4);entry[0]+=1
        for i,s in enumerate(shared.SEEDS):entry[i+1]+=s in r["errors"]
    d.immutable(out/"summary.json",dict(n=len(items),missing=len(missing),failures=grouped,
        pixels=dict(Counter(r["detail"] for r in missing if "detail" in r)),
        alternate_candidate_items=sum(bool(r["alternate_ok_candidates"]) for r in missing),searched_pools=sorted(map(str,pools))))


if __name__=="__main__":
    run(Path(sys.argv[1]))
