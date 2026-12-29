"""CPU-only full input checks for MQ141 and separate audit of the early Q8 capture.

python -B scripts/mq141_preflight.py q4|q8|iv ASSETS MODELS MQ8 INPUTS PIN OUT
Never load model weights. Verify real image preprocessing, length and suffixes.
"""
import argparse
from collections import Counter
import os
from pathlib import Path
import numpy as np
from mq8_data import digest,dump
from mq77_inputs import load,seal
from mq77_policy import require
from mq91_backend import text_ids,CONTEXT
from mq91_views import tiles
from mq140_tokens import setup,letter_tokens
from mq141_inputs import MODELS,PLAN,HISTORY,ROSTER
import mq141_requests as req


def frozen(src,pin):
    meta=seal(src,pin)
    require(meta["history"]==HISTORY and meta["source"]==ROSTER and meta["plan"]==digest(PLAN)
            and meta["renderer"]==digest(Path(req.__file__)),"sample version")
    return load(src/"rows.json")


def legacy(pro,assets,records):
    import torch
    from mq57_capture import batch
    groups={}
    details=[]
    for entry in records:
        row=entry["row"]
        im=req.image(assets,row)
        item=req.api.prepare(row["question"],row["options"],"D1",None)
        counts=groups.setdefault(row["reason"],Counter())
        counts["questions"]+=1
        choices=[]
        for s,raw in enumerate(entry["pair"]):
            ask,=req.api.requests(item,s,"q8")
            text=req.runtime.visible(ask,row["part"])["text"]
            require(text=="\n".join([row["question"],*raw["options"],"Answer with the option letter only."]),
                    "legacy prompt")
            user=dict(role="user",content=[dict(type="image",image=im),dict(type="text",text=text)])
            old=pro.apply_chat_template([user],tokenize=True,add_generation_prompt=True,
                                        return_dict=True,return_tensors="pt")
            now=batch(pro,[(im,text)])
            same={k:torch.equal(old[k],now[k]) for k in
                  ("input_ids","attention_mask","pixel_values","image_grid_thw")}
            length=old["input_ids"].shape[-1]==raw["length"]
            counts["length"]+=int(length)
            for k,v in same.items():
                counts[k]+=int(v)
            counts["matched"]+=int(all(same.values()) and length)
            a,b=raw["scores"]
            choices.append(0 if abs(a-b)<=1e-12 else (1 if b>a else -1))
            details.append(dict(uid=row["uid"],shift=s,text=req.checksum(text),same=same,length=length))
        a,b=choices
        counts["repeat_A"]+=int(a==b==-1)
        counts["repeat_B"]+=int(a==b==1)
        counts["stable"]+=int(a*b==-1)
        counts["any_tie"]+=int(a*b==0)
    return groups,details


def main(model,assets,models,teacher,src,pin,out):
    import torch,transformers
    from mq57_capture import batch
    require(os.environ.get("CUDA_VISIBLE_DEVICES")=="","CPU check only")
    torch.set_num_threads(1)
    rows=frozen(src,pin)
    prior=load(src/"reference.json")
    tok,template,revision,pro=setup(model,teacher,models)
    require(letter_tokens(tok)==[32,33,34,35],"letter mapping")
    stats=Counter()
    meta=dict(model=model,revision=revision,torch=torch.__version__,transformers=transformers.__version__)
    if model=="iv":
        import sys
        template=sys.modules["mq140_iv_template"].get_conv_template("internvl2_5")
    details=[]
    for row in rows:
        v=prior[row["uid"]]["models"][model]
        jobs=v["jobs"]
        photos=req.materialize(assets,row,jobs)
        stats["views"]+=len(photos)
        for key,job in jobs["unique"].items():
            im=photos[job["view"]]
            spec=job["spec"]
            text=spec["text"]
            if model=="iv":
                n=len(tiles(im))
                ids=text_ids(tok,template,text,n)
                from mq91_backend import message
                prefix=message(template,text,n)
                require(tok.encode(prefix)==ids and ids.count(CONTEXT)==n*256 and len(ids)<4096,"IV prefix")
            else:
                n=0
                z=batch(pro,[(im,text)])
                ids=z["input_ids"][0].tolist()
                require(int(z["attention_mask"].sum())==len(ids) and z["image_grid_thw"].shape==(1,3)
                        and torch.isfinite(z["pixel_values"]).all(),"Qwen pixels")
                prefix=template(text)
            if spec["n"]:
                # Qwen expands the image placeholder in a separate processor step.
                # Compare the exact suffix after processing the joint image and text.
                for i,letter in enumerate("ABCD"[:spec["n"]]):
                    if model=="iv":
                        seq=tok.encode(prefix+letter)
                    else:
                        seq=pro(text=[prefix+letter],images=[im],padding=True,return_tensors="pt")["input_ids"][0].tolist()
                    require(seq==ids+[32+i],"letter suffix")
                    stats["letter_checks"]+=1
            else:
                stats["ring_requests"]+=1
            if spec["n"]==4:
                stats["four_orders"]+=1
            stats["inputs"]+=1
            stats["tokens"]+=len(ids)
            stats["logical_tiles"]+=n
            if key in v["packets"]:
                prev=v["packets"][key]
                stats["compared"]+=1
                stats["match"]+=int((prev["tokens"],prev["tiles"])==(len(ids),n))
            details.append(dict(uid=row["uid"],key=key,tokens=len(ids),tiles=n,encoded=req.checksum(ids)))
    summary=dict(**meta,stats=stats)
    out.mkdir()
    if model=="q8":
        summary["early"],details_early=legacy(pro,assets,load(src/"early.json"))
        dump(out/"early_checks.json",details_early)
    dump(out/"observations.json",details)
    dump(out/"summary.json",summary)
    dump(out/"seal.json",dict(sample=pin,code=digest(Path(__file__)),files={f.name:digest(f) for f in out.iterdir()}))
    print(summary,digest(out/"seal.json"),flush=True)
    require(stats["match"]==stats["compared"] and stats["four_orders"]==8,"preflight drift")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("model",choices=MODELS)
    for k in ("assets","models","teacher","src","pin","out"):
        p.add_argument(k,type=str if k=="pin" else Path)
    main(**vars(p.parse_args()))
