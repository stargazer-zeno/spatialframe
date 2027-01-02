"""Encode equal-area interventions on the MQ203 eligible pool without labels.

python -B scripts/mq204_capture.py CACHE MQ198 MQ200 MQ203 WEIGHTS OUT [--shared]
Uses pinned local CLIP weights and writes embeddings and crop/mask receipts.
"""
from argparse import ArgumentParser
from pathlib import Path
from time import monotonic,sleep
import numpy as np
from PIL import Image
from mq200_capture import (assets,validate,records,locate,index,rgb,json_at,gpu_setup,seal,
                           PANEL,SIZE,TEXTS,dump,digest,require,same,sources,WEIGHTS)
from mq203_lock import inputs,replay,code as previous,table,receipt,ACTORS
from mq204_mask import SEED,MODES,pose_crop,variants

PLAN = Path(__file__).resolve().parents[1]/"reports/mq204_masks/protocol.md"
PIN = "694ddf57468fa9d22b60e66fa6ef4f2544c52e5f4cb90681163e5d92a86bf8c6"
VISIBLE = "bdf6b68e47d2a627bded1a7283718f57c36865b89cccb2cc76b2acce6f567d97"


def code():
    require(digest(PLAN)==PIN,"protocol")
    return previous()+[PIN,VISIBLE,WEIGHTS]+sources("204_mask","204_capture")


def bank(visible,before,past):
    require(receipt(visible/"blind",VISIBLE,previous())["parent"]==ACTORS,"visible")
    rows,a = inputs(before,past)
    old = table(visible/"blind/selected.npz")
    for name,value in replay(rows,a)[0].items():
        same(old[name],value)
    same([a["valid"].sum(),(old["eligible"]==1).sum(),old["eligible"].min()],[330,16,1])
    return rows,a,old


def infer(patches,proc,model,torch):
    tokens = proc(text=list(TEXTS),images=list(patches),padding=True,return_tensors="pt")
    require(tuple(tokens["pixel_values"].shape)==(len(patches),3,224,224),"processor")
    t = monotonic()
    with torch.inference_mode():
        z = model(**{k:a.to("cuda") for k,a in tokens.items()})
        logits = z.logits_per_image.detach().cpu().numpy().astype(float)
        img = z.image_embeds.cpu().numpy()
        txt = z.text_embeds.cpu().numpy()
        scale = float(model.logit_scale.exp())
    elapsed = monotonic()-t
    gap = validate((img,txt,scale),logits)
    return dict(seconds=elapsed,gap=gap,scale=scale),dict(image=img,text=txt,logits=logits)


def capture(cache,past,before,visible,weights,out,shared=False):
    import transformers
    from v4_s3d_patch import models
    versions = code()
    rows,a,old = bank(visible,before,past)
    roster = records(past/"panel")
    spec = assets(weights)
    torch,cfg = gpu_setup()
    torch.backends.cudnn.allow_tf32 = False
    out.mkdir()
    t = monotonic()
    proc,model = models()
    model = model.float().to("cuda").eval()
    require(all(p.dtype==torch.float32 for p in model.parameters()),"CLIP dtype")
    torch.cuda.synchronize()
    init = monotonic()-t
    dump(out/"config.json",dict(**cfg,weights=spec,texts=TEXTS,shared=shared,mask_seed=SEED,modes=MODES,precision="float32",
           tf32=False,processor=type(proc.image_processor).__name__,transformers=transformers.__version__))
    native = json_at(before/"capture/config.json")
    current = json_at(out/"config.json")
    for field in ("precision","weights","texts","tf32","processor","transformers","torch","numpy"):
        require(native[field]==current[field],field)
    offset = 0
    counts = elapsed = gap = 0
    for pair,q in enumerate(roster):
        require(digest(index(cache,q["clip"]))==q["receipt"],"media receipt")
        d,r = locate(cache,q["clip"],PANEL,q["views"])
        for j,h in enumerate(q["hashes"]):
            n = 2*pair+j
            row = rows[n]
            pos = q["first"]+j
            require(row["sha"]==r["files"][f"{pos}.rgb"][1]==h,"image")
            im = Image.fromarray(rgb(d,r,pos))
            same(im.size,SIZE)
            meta = json_at(before/"capture"/f"{n:03d}.json")
            require(meta["sha"]==h,"native source")
            trace,patches = [],[]
            for k,box in enumerate(row["boxes"][1:],1):
                pic,bounds = pose_crop(im,box,meta,k)
                if a["valid"][offset]:
                    group,rec = variants(pic,bounds,a["points"][offset],n,k)
                    trace.append(rec)
                    patches.extend(group)
                offset += 1
            require(len(trace)==old["eligible"][n],"candidate pool")
            item,f = infer(patches,proc,model,torch)
            item["trace"] = trace
            if shared:
                sleep(4*item["seconds"])
            np.savez(out/f"{n:03d}.npz",**f)
            dump(out/f"{n:03d}.json",dict(**item,sha=h,number=n))
            elapsed += item["seconds"]
            gap = max(gap,item["gap"])
            counts += len(f["logits"])
            if (n+1)%10==0:
                print("images",n+1,"encodings",counts,"elapsed",round(monotonic()-t,2))
    stats = dict(views=len(rows),native_verified=offset,encodings=counts,texts=TEXTS,
                 modes=MODES,mask_seed=SEED,max_dot_gap=gap,
                 inference_seconds=elapsed,initialization=init,total_seconds=monotonic()-t,
                 peak_mib=torch.cuda.max_memory_allocated()/2**20)
    same([counts,offset],[1320,381])
    dump(out/"work.json",stats)
    print(stats)
    seal(out,versions,parent=VISIBLE)


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    for k in ("cache","past","before","visible","weights","out"):
        p.add_argument(k,type=Path)
    p.add_argument("--shared",action="store_true")
    capture(**vars(p.parse_args()))
