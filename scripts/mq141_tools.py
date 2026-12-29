"""One-card training smoke for MQ141. First capture observations, then resolve depth.

python -B scripts/mq141_tools.py pose|depth ASSETS MODELS INPUTS PIN RUN
Use MQ33 and MQ79 environments respectively. Save actual observations, failed
attempts and per-policy bills. A missing backend is a system error.
"""
import argparse
import json
import os
from pathlib import Path
import time
import numpy as np
from mq8_data import dump,digest,read
from mq77_inputs import seal
from mq77_policy import require
from mq141_preflight import frozen
import mq141_requests as req


def gpu():
    import torch
    uuid=os.environ.get("CUDA_VISIBLE_DEVICES","")
    require(uuid.startswith("GPU-") and "," not in uuid and torch.cuda.device_count()==1
            and torch.cuda.is_bf16_supported(),"one assigned BF16 device")
    def norm(k):
        return str(k).lower().removeprefix("gpu-").replace("-","")
    require(norm(torch.cuda.get_device_properties(0).uuid)==norm(uuid),"device changed")
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    return dict(uuid=uuid,name=torch.cuda.get_device_name(),host=os.uname().nodename,
                pid=os.getpid(),torch=torch.__version__,cuda=torch.version.cuda)


def close(root,meta):
    dump(root/"seal.json",dict(**meta,files={p.name:digest(p) for p in root.iterdir()}))
    print(root,digest(root/"seal.json"),flush=True)


class NeedsDepth(Exception):
    """Defer to the depth environment without answering or billing an extra attempt."""


def dispatch(row,cache,tools=None,im=None,depth=None):
    def get(key,arg,fn):
        if key not in cache:
            require(tools is not None,"unexpected uncaptured request")
            start=time.monotonic()
            try:
                value=fn()
                failure=False
            except req.api.ObservationUnavailable:
                value,failure=None,True
            cache[key]=dict(args=arg,value=value,failed=failure,seconds=time.monotonic()-start)
        record=cache[key]
        require(record["args"]==arg,"incompatible cached observation")
        if record["failed"]:
            raise req.api.ObservationUnavailable
        return record["value"]

    def frame():
        return get("frame",None,lambda:[list(im.size),tools.joints(im,[[0,0,*im.size]])[0]])

    def maps():
        if depth is None:
            raise NeedsDepth
        return depth()

    def detect(q):
        names=["person"]+([q["noun"]] if q["noun"] else [])
        return get("detect",q,lambda:{k:tools.detect(im,k) for k in names})

    def crop(k,box):
        return get("crop_"+str(k),list(box),lambda:tools.joints(im,[list(box)])[0])

    deferred=False
    items,bills={},{}
    for arm in req.api.ARMS:
        try:
            item,bill=req.runtime.measure(row["question"],row["options"],arm,frame,maps,detect,crop)
        except NeedsDepth:
            deferred=True
            continue
        items[arm],bills[arm]=item,dict(bill)
    return items,bills,deferred


def pose(rows,assets,models,pin,run):
    from mq33_backends import Instruments,versions
    from mq33_inputs import verify_models,WEIGHTS
    cfg=gpu()
    v=versions()
    require(all(v[k]==s for k,s in dict(onnxruntime="1.23.2",rtmlib="0.0.16",
             torch="2.6.0+cu124",transformers="5.14.1").items()),"pose environment")
    verify_models(models)
    root=run/"pose"
    root.mkdir()
    dump(root/"config.json",dict(**cfg,versions=v,weights=WEIGHTS,seed=20261226))
    model=Instruments(models)
    with (root/"data.jsonl").open("x") as f:
        for row in rows:
            cache={}
            _,_,defer=dispatch(row,cache,model,req.image(assets,row))
            print(json.dumps(dict(uid=row["uid"],cache=cache,depth=defer),allow_nan=False),file=f,flush=True)
    close(root,dict(sample=pin,code=digest(Path(__file__))))


def depth(rows,assets,models,pin,run):
    import torch,transformers
    from PIL import Image
    from mq79_capture import DEPTH,FILES,SEED
    cfg=gpu()
    torch.manual_seed(SEED)
    require(transformers.__version__=="5.17.0","depth environment")
    prev=run/"pose"
    hash_prev=digest(prev/"seal.json")
    require(seal(prev,hash_prev)["sample"]==pin,"pose source")
    data=read(prev/"data.jsonl")
    root=run/"observed"
    root.mkdir()
    dump(root/"config.json",dict(**cfg,seed=SEED,depth=DEPTH,transformers=transformers.__version__))
    if any(x["depth"] for x in data):
        folder=models/"Depth-Anything-V2-Small-hf"/"versions"/DEPTH
        require(all(digest(folder/k)==v for k,v in FILES.items()),"depth revision")
        proc=transformers.AutoImageProcessor.from_pretrained(folder,local_files_only=True)
        model=transformers.AutoModelForDepthEstimation.from_pretrained(
              folder,local_files_only=True,dtype=torch.float32).eval().to("cuda")
    with (root/"data.jsonl").open("x") as f,torch.inference_mode():
        for i,(row,r) in enumerate(zip(rows,data,strict=True)):
            require(r["uid"]==row["uid"],"sensor order")
            elapsed=None
            maps=None
            if r["depth"]:
                im=req.image(assets,row)
                start=time.monotonic()
                batch=proc(images=[im,im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)],return_tensors="pt")
                z=model(**batch.to("cuda")).predicted_depth
                maps=torch.nn.functional.interpolate(z[:,None].float(),size=im.size[::-1],
                     mode="bicubic",align_corners=False)[:,0].cpu().numpy()
                elapsed=time.monotonic()-start
                require(maps.shape==(2,im.height,im.width) and np.isfinite(maps).all(),"maps")
                np.save(root/f"{i}.npy",maps,allow_pickle=False)
            items,bills,defer=dispatch(row,r["cache"],depth=(lambda:maps) if r["depth"] else None)
            require(not defer and len(items)==7,"unresolved observation")
            print(json.dumps(dict(uid=row["uid"],items=items,bills=bills,depth_seconds=elapsed),
                             allow_nan=False),file=f,flush=True)
    close(root,dict(sample=pin,pose=hash_prev,code=digest(Path(__file__))))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("step",choices=["pose","depth"])
    for k in ("assets","models","src","pin","run"):
        p.add_argument(k,type=str if k=="pin" else Path)
    a=p.parse_args()
    (pose if a.step=="pose" else depth)(frozen(a.src,a.pin),a.assets,a.models,a.pin,a.run)
