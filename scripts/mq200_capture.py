"""Compute one CLIP vector per automatic person box and lock single-image choices.

python -B scripts/mq200_capture.py CACHE MQ198 WEIGHT_RECEIPT OUT [--shared]
Set SPATIALFRAME_CLIP to the local pinned directory. No reference locations or labels.
"""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from time import monotonic,sleep
import numpy as np
from PIL import Image
from mq180_data import dump, digest, require, same, receipt
from mq188_media import locate, index, rgb, json_at
from mq189_capture import gpu_setup, seal, PANEL, SIZE
from mq193_fit import sources
from mq198_capture import recover, records, code as previous
from mq200_policy import ROUTES, TEXTS, arm, policy, crop

PLAN = Path(__file__).resolve().parents[1]/"reports/mq200_actor/protocol.md"
PIN = "df7f213a38a969302b9d86d990ac6ff35f82f24e970a4f47be487b6eb5c0d66a"
POSE = "a7cd86ef1a426190218a86eb4fc094949dbe2801da7cc4fe29379043df92ab79"
WEIGHTS = "ca106892294fdac4f088cb2a0f15ea336925578e12d080c9bf4fc1c1cc16a9c2"


def code():
    require(digest(PLAN)==PIN,"protocol")
    prior = [digest(Path(__file__).with_name("v4_s3d_patch"+suffix+".py")) for suffix in ("","_assets")]
    return previous()+prior+[PIN,POSE,WEIGHTS]+sources("200_policy","200_capture")


def poses(past):
    rows = recover(past/"panel",past/"capture",POSE)
    sizes = np.array([len(r["boxes"])-1 for r in rows])
    same([len(rows),sizes.sum(),(sizes==1).sum(),sizes.max()],[130,381,13,8])
    same(sizes,[r["info"]["people"] for r in rows])
    require(sizes.min()>=1,"coverage")
    return rows


def assets(path):
    from v4_s3d_patch_assets import BASE, REV, REPO
    require(digest(path)==WEIGHTS,"weight record")
    d = json_at(path)
    require((d["repo"],d["revision"],BASE.name)==(REPO,REV,REV),"model identity")
    for name,value in d["files"].items():
        require(digest(BASE/name)==value,"asset mismatch")
    return d


def validate(features,logits):
    img,txt,scale = features
    require(img.shape==(len(logits),512) and txt.shape==(3,512) and logits.shape==(len(img),3)
            and np.isfinite(logits).all() and scale>0,"embedding layout")
    for a in img,txt:
        np.testing.assert_allclose(np.linalg.norm(a,axis=1),1,rtol=1e-5,atol=1e-6)
    gap = abs(img.astype(float)@txt.astype(float).T*scale-logits)
    require(gap.max()<.0001,"CLIP scaled cosine")
    return float(gap.max())


def infer(im,boxes,joints,original,proc,model,torch):
    patches,bounds = zip(*(crop(im,b) for b in boxes),strict=True)
    upper = [arm(p,im.size) for p in joints]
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
    selected = policy(original,upper,logits)
    item = dict(upper=upper,bounds=bounds,choices=selected,seconds=elapsed,gap=gap,scale=scale,
                crop_hash=[sha256(p.tobytes()).hexdigest() for p in patches])
    return item,dict(image=img,text=txt,logits=logits)


def capture(cache,past,weights,out,shared=False):
    import transformers
    from v4_s3d_patch import models
    versions = code()
    rows = poses(past)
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
    dump(out/"config.json",dict(**cfg,weights=spec,texts=TEXTS,shared=shared,precision="float32",
           tf32=False,processor=type(proc.image_processor).__name__,transformers=transformers.__version__))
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
            item,f = infer(im,row["boxes"][1:],row["joints"][1:],row["choices"],proc,model,torch)
            if shared:
                sleep(4*item["seconds"])
            np.savez(out/f"{n:03d}.npz",**f)
            dump(out/f"{n:03d}.json",dict(**item,sha=h,number=n))
            elapsed += item["seconds"]
            gap = max(gap,item["gap"])
            counts += len(f["logits"])
            if (n+1)%10==0:
                print("images",n+1,"boxes",counts,"elapsed",round(monotonic()-t,2))
    stats = dict(views=len(rows),boxes=counts,texts=TEXTS,policies=ROUTES,max_dot_gap=gap,
                 inference_seconds=elapsed,initialization=init,total_seconds=monotonic()-t,
                 peak_mib=torch.cuda.max_memory_allocated()/2**20)
    require(counts==381,"boxes")
    dump(out/"work.json",stats)
    print(stats)
    seal(out,versions,parent=POSE)


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    for k in ("cache","past","weights","out"):
        p.add_argument(k,type=Path)
    p.add_argument("--shared",action="store_true")
    capture(**vars(p.parse_args()))
