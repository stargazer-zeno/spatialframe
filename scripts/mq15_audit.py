"""Verify MQ15 public DSR inputs without reading labels or answer columns.

Usage: python -B scripts/mq15_audit.py DS DEV_PLAN OUT.json [--hold HOLD_PLAN]
Reads the original training questions, frozen pools, public seals and selected
PNGs. Writes path-free aggregate counts, timing errors and overlap checks.
Cross-split overlap is reported with status review and exit 2. Repetition
within a clip is counted separately and does not cause a failure.
"""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
import re

TRAIN = "e001476b45c345af2e974d3aff3f8c80913c3b92c3336e335874f4b051b9ad34"
SEED = 20261226
TYPES = ("rel_dir", "abs_dir")
SIZE = {"dev":32, "hold":96}
COLUMNS = ["type","videoID","question","options"]


def check(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def token(*values):
    return sha256(json.dumps([SEED,*values],separators=(",",":")).encode()).hexdigest()


def pools(meta):
    """Validate global source disjointness including every reserve slot."""
    sources, ids, sizes = set(),set(),{}
    check(set(meta)==set(TYPES),"unexpected pool types")
    for typ in TYPES:
        sizes[typ]={}
        check(set(meta[typ])==set(SIZE),"unexpected splits")
        for split,n in SIZE.items():
            group=meta[typ][split]
            check(n<=len(group)<=n+(16 if split=="hold" else 0),"bad pool size")
            sizes[typ][split]=len(group)
            for r in group:
                source,_,segment=r["videoID"].rpartition("_")
                check(source and segment.isdigit() and source==r["source"] and
                      r["source_hash"]==token(source) and r["type"]==typ,"invalid source")
                check(source not in sources and r["id"] not in ids,"source reuse in frozen pools")
                ids.add(r["id"])
                sources.add(source)
    return dict(source_count=len(sources),allocation=sizes)


def selection(meta,split):
    """Any fallback must be a recorded rejection from the preordered pool."""
    groups=meta["pools"]
    n=SIZE[split]
    selected=[]
    for typ in TYPES:
        rejected=set()
        if split=="hold":
            rejected={q["id"] for q in meta["exclusions"] if q["stage"]=="decode" and q["type"]==typ}
        eligible=[r for r in groups[typ][split] if r["id"] not in rejected]
        check(len(eligible)>=n,"exhausted frozen pool")
        selected.extend(eligible[:n])
    check([r["id"] for r in selected]==meta["selected"],"selection differs from lock")
    return selected


def timing(item,row):
    """Recreate desired times directly from the native question, in seconds."""
    times=[f["time"] for f in row["frames"]]
    sub=row["indices"]
    check(len(times)==32 and all(math.isfinite(t) for t in times)
          and times==sorted(set(times)),"invalid frame times")
    check(len(sub)==16 and sub==sorted(set(sub)) and sub[0]==0 and sub[-1]==31
          and all(type(k) is int for k in sub),"invalid subsampling")
    a,b,*ref=map(float,re.findall(r"(\d+(?:\.\d+)?)s\b",row["question"]))
    check(item["start"]==a and item["end"]==b and 0<=a<b<=item["duration"]+.05
          and item["fps"]>0,"interval or duration mismatch")
    check(len(ref)==int(item["type"]=="abs_dir")
          and item["ref"]==(ref[0] if ref else None),"reference mismatch")
    grid=[a+(b-a)*i/31 for i in range(32)]
    grid[-1]=b
    expected=[round(i*31/15) for i in range(16)]
    if ref:
        check(a<=ref[0]<=b,"external reference")
        if a<ref[0]<b:
            j=min(range(1,31),key=lambda i:abs(grid[i]-ref[0]))
            grid[j]=ref[0]
            nearest=min(range(1,15),key=lambda i:abs(expected[i]-j))
            expected[nearest]=j
    check(expected==sub,"subsample grid or reference drift")
    err=[abs(u-v) for u,v in zip(times,grid)]
    check(max(err)<=max(.055,1.1/item["fps"]),"frame drift")
    return dict(start=err[0],end=err[-1],grid32=max(err),
                grid16=max(err[k] for k in sub),
                reference=err[grid.index(ref[0])] if ref else None)


def verify_frame(job):
    from PIL import Image
    root,entry,source=job
    path=root/entry["path"]
    check(path.resolve().is_relative_to(root) and not path.is_symlink(),"frame outside plan")
    data=path.read_bytes()
    check(sha256(data).hexdigest()==entry["sha"],"frame digest mismatch")
    with Image.open(BytesIO(data)) as image:
        check(image.format=="PNG" and image.size==(640,360) and image.mode=="RGB",
              "frame decode or size mismatch")
        return source,entry["sha"],sha256(image.tobytes()).hexdigest()


def duplicates(index):
    """Hash maps to one source entry per observed frame."""
    distinct=[set(sources) for sources in index.values()]
    return dict(unique=len(index),extra_frames=sum(map(len,index.values()))-len(index),
                within_source_extra=sum(len(items)-len(set(items)) for items in index.values()),
                between_source_hashes=sum(len(group)>1 for group in distinct),
                repeated_sources=len({s for group in distinct if len(group)>1 for s in group}))


def intersection(a,b):
    shared=set(a)&set(b)
    def exposure(z):
        return dict(frames=sum(len(z[k]) for k in shared),
                    sources=len({s for k in shared for s in z[k]}))
    return dict(shared_hashes=len(shared),dev=exposure(a),hold=exposure(b))


def aggregate(rows):
    fields=("start","end","grid16","grid32","reference")
    maximum={}
    for key in fields:
        vals=[r[key] for r in rows if r[key] is not None]
        maximum[key]=round(max(vals)*1000,6) if vals else None
    return dict(questions=len(rows),frames16=16*len(rows),frames32=32*len(rows),
                reference_count=sum(r["reference"] is not None for r in rows),
                max_absolute_error_ms=maximum)


def donor_check(rows,items,n):
    check(len(rows)==len(items)==2*n,"unexpected row count")
    for i,row in enumerate(rows):
        j=row["donor"]
        check(type(j) is int and j==(i//n)*n+(i+n//2)%n and rows[j]["donor"]==i
              and items[i]["type"]==items[j]["type"]
              and items[i]["source"]!=items[j]["source"],"invalid donor")
    return dict(valid_rows=len(rows),reciprocal_pairs=n)


def verify_split(plan,table,split,lock):
    plan=plan.resolve()
    meta=read(plan/"split.json")
    seal=read(plan/"public.seal.json")
    data=(plan/"public.jsonl").read_bytes()
    check(meta["pools"]==lock["pools"] and meta["identity"]==lock["identity"],
          "frozen pool or extraction configuration drift")
    check(meta["split"]==seal["split"]==split and seal["seed"]==SEED
          and seal["train"]==TRAIN and seal["code"]==meta["identity"]["code"]
          and seal["files"]=={"public.jsonl":sha256(data).hexdigest()},"public seal mismatch")
    rows=list(map(json.loads,data.splitlines()))
    check(seal["n"]==len(rows),"public count mismatch")
    items=selection(meta,split)
    pairs=donor_check(rows,items,SIZE[split])
    ids=meta["selected"]
    check([m["id"] for m in meta["media"]]==ids,"clip manifest mismatch")
    native=table.take(ids,columns=COLUMNS).to_pylist()
    check(len(native)==len(rows),"missing training rows")
    jobs,paths,errors=[],set(),defaultdict(list)
    for row,item,q in zip(rows,items,native):
        check(set(row)=={"question","options","frames","indices","donor"},
              "unexpected input fields")
        check(q["type"]==item["type"] and q["videoID"]==item["videoID"]
              and q["question"]==row["question"] and len(row["options"])==4
              and q["options"]==[k+". "+v for k,v in zip("ABCD",row["options"])]
              and item["fingerprint"]==token(q["videoID"],q["question"],row["options"]),
              "training question mismatch")
        check(len(re.findall(r"initial bounding box coordinates \[\d+,\d+,\d+,\d+\]",
                             row["question"]))==2,"expected two initial boxes")
        errors[item["type"]].append(timing(item,row))
        for frame in row["frames"]:
            check(set(frame)=={"path","sha","time"} and frame["path"] not in paths,
                  "frame fields or path reuse")
            check(Path(frame["path"]).parent==Path("frames")/item["fingerprint"],
                  "frame assigned to wrong video")
            paths.add(frame["path"])
            jobs.append((plan,frame,item["source"]))
    index={key:defaultdict(list) for key in ("bytes","rgb","clip")}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for source,raw,rgb in pool.map(verify_frame,jobs):
            index["bytes"][raw].append(source)
            index["rgb"][rgb].append(source)
    for row,clip in zip(items,meta["media"]):
        index["clip"][clip["media_sha256"]].append(row["source"])
    result=dict(total=aggregate(errors["rel_dir"]+errors["abs_dir"]),
                types={k:aggregate(v) for k,v in errors.items()},
                source_count=len({r["source"] for r in items}),donors=pairs,
                unique_frame_paths=len(paths),
                duplicates={k:duplicates(v) for k,v in index.items()})
    return result,index


def audit(data,dev,hold=None):
    import pyarrow.dataset as ds
    lock=read(dev/"split.json")
    # Hash the pinned file as opaque bytes, project only public training fields.
    source=data/"data/train_qa_pairs.parquet"
    check(sha256(source.read_bytes()).hexdigest()==TRAIN==lock["identity"]["train"]
          and sha256((data/"video_paths.json").read_bytes()).hexdigest()==lock["identity"]["index"]
          and lock["identity"]["seed"]==SEED,"training snapshot mismatch")
    table=ds.dataset(str(source),format="parquet")
    out=dict(status="ok",frozen=pools(lock["pools"]),seed=SEED)
    out["dev"],dev_index=verify_split(dev,table,"dev",lock)
    if hold is not None:
        out["hold"],hold_index=verify_split(hold,table,"hold",lock)
        out["cross_split"]={k:intersection(dev_index[k],hold_index[k]) for k in dev_index}
        if any(d["shared_hashes"] for d in out["cross_split"].values()):
            out["status"]="review"
    return out


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    parser.add_argument("dev",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--hold",type=Path)
    args=parser.parse_args()
    check(not args.output.exists(),"audit output already exists")
    report=audit(args.data,args.dev,args.hold)
    with args.output.open("x",encoding="utf-8") as f:
        json.dump(report,f,sort_keys=True,indent=2,allow_nan=False)
        f.write("\n")
    print(json.dumps(report,sort_keys=True))
    if report["status"]=="review":
        raise SystemExit(2)
