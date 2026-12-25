"""P0 local crop comparisons. From the repo root, run python scripts/mq10_crops.py
prepare INPUT PLAN, infer INPUT PLAN RUN --model PATH, then score INPUT PLAN RUN.
INPUT is the sealed directory made by mq10_evidence. The first two modes never
load target labels. No model inference in prepare or score. Private outputs only.
"""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import os
import sys
import time

from mq8_data import checked, dump, digest

CONDITIONS = ("hands","neighbor","wrong")
REVISIONS = {"Qwen3-VL-8B-Instruct":"0c351dd01ed87e9c1b53cbc748cba10e6187ff3b",
             "Qwen3.5-4B":"851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"}


def input_rows(src):
    rows = checked(src,"public.jsonl","seal.json")
    for r in rows:
        assert set(r)=={"id","image","sha","question","points","size"}
        assert len(r["points"])==2 and r["points"][0][0]<r["points"][1][0]
        assert digest(Path(r["image"]))==r["sha"]
    assert len({r["id"] for r in rows})==len(rows)
    return rows


def plan(rows):
    from mq10_evidence import neighbor
    by_sha = defaultdict(list)
    for r in rows:
        by_sha[r["sha"]].append(r)
    groups = defaultdict(list)
    for sha,items in sorted(by_sha.items()):
        groups[len(items)].append(sha)
    alt = {}
    for group in groups.values():
        assert len(group)>1
        for i,sha in enumerate(group):
            alt[sha] = group[(i+1)%len(group)]
    for r in rows:
        for condition in CONDITIONS:
            ref = by_sha[alt[r["sha"]]][0] if condition=="wrong" else r
            hands = ref["points"]
            w,h = ref["size"]
            near = neighbor(hands,ref["size"])
            # Same field of view for both hands and controls. Never pad beyond the frame.
            border = min(min(x,y,w-x,h-y) for x,y in hands+near)
            span = max(abs(a-b) for a,b in zip(*hands))
            edge = int(min(.40*min(w,h),2*border,1.6*span))
            assert edge>=2
            p = near if condition=="neighbor" else hands
            boxes = []
            for x,y in p:
                a,b = round(x-edge/2),round(y-edge/2)
                assert 0<=a<=w-edge and 0<=b<=h-edge
                boxes.append([a,b,a+edge,b+edge])
            for order in (0,1):
                yield dict(id=r["id"],condition=condition,order=order,sha=ref["sha"],
                           boxes=boxes[::-1] if order else boxes)


def crops(record,images):
    image = images[record["sha"]]
    return [image.crop(box).resize((320,320),resample=3) for box in record["boxes"]]


def load_images(rows):
    from PIL import Image
    images = {}
    for r in rows:
        if r["sha"] not in images:
            with Image.open(r["image"]) as im:
                assert list(im.size)==r["size"]
                images[r["sha"]] = im.convert("RGB")
    return images


def prepare(src,folder):
    rows = input_rows(src)
    ims = load_images(rows)
    jobs = list(plan(rows))
    hashes = {}
    folder.mkdir()
    with (folder/"jobs.jsonl").open("x") as f:
        for record in jobs:
            key = (record["id"],record["condition"])
            h = [sha256(im.tobytes()).hexdigest() for im in crops(record,ims)]
            if record["order"]:
                assert h==hashes[key][::-1]
            else:
                hashes[key] = h
            print(json.dumps(dict(record,hashes=h)),file=f)
    assert len(hashes)==3*len(rows)
    dump(folder/"seal.json",dict(files={"jobs.jsonl":digest(folder/"jobs.jsonl")},
         public=digest(src/"public.jsonl"),n=len(jobs),code=digest(Path(__file__))))
    print("prepared",len(rows),"queries",len(ims),"images",len(jobs),"inputs")


def verified(src,folder):
    rows = input_rows(src)
    seal = json.loads((folder/"seal.json").read_bytes())
    assert seal["public"]==digest(src/"public.jsonl")
    jobs = checked(folder,"jobs.jsonl","seal.json")
    assert len(jobs)==seal["n"]==6*len(rows)
    for r,expected in zip(jobs,plan(rows)):
        assert {k:r[k] for k in expected}==expected
    return rows,jobs


def infer(src,folder,out,path,batch):
    import torch
    import transformers
    from PIL import __version__ as pillow
    rows,jobs = verified(src,folder)
    ims = load_images(rows)
    questions = {r["id"]:r["question"] for r in rows}
    assert torch.cuda.is_available() and torch.cuda.device_count()==1
    assert path.name in REVISIONS and batch>0
    start = time.monotonic()
    out.mkdir()
    torch.set_num_threads(2)
    torch.manual_seed(20261225)
    cls = transformers.AutoModelForImageTextToText
    if path.name=="Qwen3.5-4B":
        cls = transformers.Qwen3_5ForConditionalGeneration
        rev = json.loads(Path("artifacts/paired_diagnostic_v2/model_manifest.json").read_bytes())["resolved_revision"]
    else:
        meta = json.loads((path/".download/final-audit.json").read_bytes())
        assert meta["result"]=="PASS"
        rev = meta["revision"]
    assert rev==REVISIONS[path.name]
    pro = transformers.AutoProcessor.from_pretrained(path,local_files_only=True)
    pro.tokenizer.padding_side = "left"
    # Transformers 5 also uses SizeDict, which supports item assignment only.
    pro.image_processor.size["shortest_edge"] = 65536
    pro.image_processor.size["longest_edge"] = 131072
    tokens = [pro.tokenizer.encode(v,add_special_tokens=False) for v in "AB"]
    assert all(len(t)==1 for t in tokens) and tokens[0]!=tokens[1]
    dump(out/"config.json",dict(batch=batch,revision=rev,model=path.name,
         seed=20261225,code=digest(Path(__file__)),jobs=digest(folder/"jobs.jsonl"),
         tokens=tokens,torch=torch.__version__,transformers=transformers.__version__,
         device=torch.cuda.get_device_name(),python=sys.version,pillow=pillow,
         pixels=[65536,131072],dtype="bfloat16",host=os.uname().nodename,pid=os.getpid()))
    model = cls.from_pretrained(path,local_files_only=True,dtype=torch.bfloat16,
                               attn_implementation="sdpa",device_map={"":"cuda:0"}).eval()
    weight = model.get_output_embeddings().weight[[v[0] for v in tokens]].float().detach()
    with torch.inference_mode(), (out/"logits.jsonl").open("x") as f:
        for k in range(0,len(jobs),batch):
            chunk = jobs[k:k+batch]
            texts,images = [],[]
            for job in chunk:
                pair = crops(job,ims)
                assert [sha256(im.tobytes()).hexdigest() for im in pair]==job["hashes"]
                images.extend(pair)
                prompt = (questions[job["id"]]+" Choose the crop centered on the requested hand."
                          " Answer with only A or B.")
                content = [dict(type="text",text="A "),dict(type="image"),
                           dict(type="text",text=" B "),dict(type="image"),dict(type="text",text=prompt)]
                texts.append(pro.apply_chat_template([dict(role="user",content=content)],
                             tokenize=False,add_generation_prompt=True,enable_thinking=False))
            data = pro(text=texts,images=images,padding=True,return_tensors="pt").to("cuda")
            assert len(data["image_grid_thw"])==2*len(chunk) and data["attention_mask"][:,-1].all()
            hidden = model.model(**data,use_cache=False).last_hidden_state[:,-1].float()
            values = hidden@weight.T
            assert torch.isfinite(values).all()
            for job,value in zip(chunk,values.tolist()):
                print(json.dumps(dict(id=job["id"],order=job["order"],condition=job["condition"],
                                      ab=value)),file=f)
            if k%(batch*10)==0:
                print(k+len(chunk),len(jobs),flush=True)
    dump(out/"seal.json",dict(n=len(jobs),elapsed=time.monotonic()-start,
         peak=torch.cuda.max_memory_allocated(),files={k:digest(out/k) for k in ("config.json","logits.jsonl")}))
    print("sealed",len(jobs))


def summarize(rows,truth,jobs,logits):
    import numpy as np
    from mq10_evidence import metrics, paired
    assert [r["id"] for r in rows]==[r["id"] for r in truth]
    assert len(jobs)==len(logits)==6*len(rows)
    scores = {}
    for r,v in zip(jobs,logits):
        fields = ("id","condition","order")
        key = tuple(r[k] for k in fields)
        assert key==tuple(v[k] for k in fields) and key not in scores
        a,b = v["ab"]
        scores[key] = (-1)**r["order"]*(b-a)
    by_source = {}
    for name in ("mirror","visor"):
        labels = sorted([r for r in truth if r["source"]==name],key=lambda r:(r["pair"],r["id"]))
        y = np.array([r["target"] for r in labels])
        if name=="visor":
            assert all(labels[i]["pair"]==labels[i+1]["pair"] for i in range(0,len(y),2))
        result = {}
        for mode in CONDITIONS:
            arr = np.array([[scores[r["id"],mode,j] for j in range(2)] for r in labels])
            assert np.isfinite(arr).all()
            result[mode] = (paired if name=="visor" else metrics)(arr,y)
        by_source[name] = result
    return by_source


def score(src,folder,out):
    rows,jobs = verified(src,folder)
    assert json.loads((out/"config.json").read_bytes())["jobs"]==digest(folder/"jobs.jsonl")
    seal = json.loads((out/"seal.json").read_bytes())
    assert seal["files"]["config.json"]==digest(out/"config.json")
    logits = checked(out,"logits.jsonl","seal.json")
    truth = checked(src,"labels.jsonl","seal.json")
    result = summarize(rows,truth,jobs,logits)
    dump(out/"metrics.json",result)
    print(json.dumps(result))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=["prepare","infer","score"])
    p.add_argument("source",type=Path)
    p.add_argument("plan",type=Path)
    p.add_argument("output",type=Path,nargs="?")
    p.add_argument("--model",type=Path)
    p.add_argument("--batch",type=int,default=4)
    a = p.parse_args()
    if a.mode=="prepare":
        prepare(a.source,a.plan)
    elif a.mode=="infer":
        infer(a.source,a.plan,a.output,a.model,a.batch)
    else:
        score(a.source,a.plan,a.output)
