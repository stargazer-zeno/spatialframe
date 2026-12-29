"""One assigned GPU, one MQ146 phase. Called by mq146_job.sh on sealed rows.

Dispatch uses the existing MQ141 adapters. Persist all per-category detector
attempts including failed ones before the stage is sealed. No scoring.
"""
import argparse
import json
import os
from pathlib import Path
import time

from mq8_data import digest,dump,read
from mq77_inputs import seal
from mq77_policy import require
import mq141_tools as tools
import mq141_capture as backend
from mq143_smoke import columns
from mq146_freeze import read_roster,MODELS,REVISIONS,req

POSE=dict(onnxruntime="1.23.2",rtmlib="0.0.16",torch="2.6.0+cu124",transformers="5.14.1",
          pillow="10.4.0",numpy="2.2.6")


class Traced:
    def __init__(self,device,emit):
        self.device=device
        self.emit=emit
        self.calls=[]

    def joints(self,im,boxes):
        return self.device.joints(im,boxes)

    def detect(self,im,name):
        entry=dict(index=len(self.calls),name=name)
        self.emit(dict(entry,status="start"))
        start=time.monotonic()
        try:
            entry.update(status="ok",value=self.device.detect(im,name))
            return entry["value"]
        except req.api.ObservationUnavailable:
            entry.update(status="unavailable",value=None)
            raise
        except Exception as exc:
            entry.update(status="fatal",error=type(exc).__name__)
            raise
        finally:
            entry["seconds"]=time.monotonic()-start
            self.calls.append(entry)
            self.emit(entry)


def trace_check(cache,events):
    d=cache.get("detect")
    if d is None:
        require(not events,"unexpected detector")
        return
    q=d["args"]
    names=["person"]+([q["noun"]] if q["noun"] else [])
    require(0<len(events)<=len(names) and all(
        event["index"]==i and event["name"]==names[i] and event["seconds"]>=0
        for i,event in enumerate(events)),"detector order")
    for i,event in enumerate(events):
        failed=d["failed"] and i==len(events)-1
        require(event["status"]==("unavailable" if failed else "ok") and
                (event["value"] is None if failed else isinstance(event["value"],list)),"detector state")
    if d["failed"]:
        require(d["value"] is None,"failed cache")
    else:
        require(len(events)==len(names) and d["value"]=={x["name"]:x["value"] for x in events},
                "incomplete detection")


def config(key,cfg):
    require(cfg["key"]==key and cfg["revision"]==REVISIONS[key] and cfg["ids"]==columns(key)
            and cfg["torch"]=="2.6.0+cu124" and cfg["cuda"]=="12.4","frozen columns or runtime")
    if key=="iv":
        require(cfg["seed"]==20261227 and cfg["batch_tokens"]==16384 and
                cfg["template"]=="internvl2_5" and cfg["transformers"]=="4.57.3","InternVL protocol")
    else:
        require(cfg["seed"]==20261225 and cfg["batch"]==4 and not cfg["thinking"] and
                cfg["pixels"]==[65536,524288] and cfg["attention"]=="sdpa" and
                cfg["dtype"]=="bfloat16" and cfg["transformers"]=="5.17.0","Qwen protocol")


def write(file,entry):
    print(json.dumps(entry,allow_nan=False),file=file,flush=True)


def progress(stage,i,n,start):
    if i==1 or i%25==0 or i==n:
        print(stage,i,"of",n,"elapsed",round(time.monotonic()-start,2),flush=True)


def pose(rows,pin,assets,models,out,device):
    from mq33_backends import Instruments,versions
    from mq33_inputs import verify_models,WEIGHTS
    v=versions()
    require(all(v[k]==s for k,s in POSE.items()),"sensors")
    verify_models(models)
    start=time.monotonic()
    folder=out/"pose"
    folder.mkdir()
    dump(folder/"config.json",dict(**device,versions=v,weights=WEIGHTS,seed=20261226))
    model=Instruments(models)
    with (folder/"data.jsonl").open("x") as stream,(folder/"events.jsonl").open("x") as ledger:
        for i,row in enumerate(rows,1):
            cache={}
            def log(entry):
                write(ledger,dict(uid=row["uid"],**entry))
            tracer=Traced(model,log)
            im=req.image(assets,row)
            require(list(im.size)==row["size"],"dimensions")
            _,_,late=tools.dispatch(row,cache,tracer,im)
            trace_check(cache,tracer.calls)
            write(stream,dict(uid=row["uid"],cache=cache,depth=late,attempts=tracer.calls))
            progress("pose",i,len(rows),start)
    tools.close(folder,dict(sample=pin,code=digest(Path(__file__)),seconds=time.monotonic()-start))


def capture(rows,pin,assets,models,teacher,out,key,device):
    import torch,transformers
    folder=out/key
    folder.mkdir()
    d=out/"observed"
    obs=digest(d/"seal.json")
    require(seal(d,obs)["sample"]==pin,"observations")
    start=time.monotonic()
    call,params=backend.intern(models) if key=="iv" else backend.qwen(key,teacher,models)
    cfg=dict(**device,**params,key=key,transformers=transformers.__version__)
    config(key,cfg)
    dump(folder/"config.json",cfg)
    with (folder/"raw.jsonl").open("x") as f,torch.inference_mode():
        for i,(row,r) in enumerate(zip(rows,read(d/"data.jsonl"),strict=True),1):
            require(row["uid"]==r["uid"] and list(r["items"])==list(req.api.ARMS),"observations order")
            packet=backend.capture(row,r["items"],assets,key,call)
            write(f,packet)
            progress(key,i,len(rows),start)
    tools.close(folder,dict(sample=pin,observed=obs,seconds=time.monotonic()-start,
                            peak_bytes=torch.cuda.max_memory_allocated(),code=digest(Path(__file__))))


def check(key,models,teacher):
    import torch,transformers
    require(os.environ.get("CUDA_VISIBLE_DEVICES")=="" and torch.__version__=="2.6.0+cu124",
            "CPU preflight or torch")
    if key=="pose":
        from mq33_backends import versions,processor
        from mq33_inputs import verify_models
        import cv2,onnxruntime,rtmlib
        v=versions()
        require(all(v[k]==s for k,s in POSE.items()),"sensor runtime")
        verify_models(models)
        processor(models)
    else:
        from mq140_tokens import setup,letter_tokens
        for m in (("q4","q8") if key=="qwen" else ("iv",)):
            tok,_,revision,_=setup(m,teacher,models)
            require(letter_tokens(tok)==[32,33,34,35] and revision==REVISIONS[m],"template check")
        if key=="qwen":
            from mq79_capture import DEPTH,FILES
            root=models/"Depth-Anything-V2-Small-hf"/"versions"/DEPTH
            require(all(digest(root/k)==v for k,v in FILES.items()),"depth revision")
            transformers.AutoImageProcessor.from_pretrained(root,local_files_only=True)
    print("checked",key,torch.__version__,transformers.__version__)


def main(stage,mode,base,assets,models,teacher,out):
    if stage.startswith("check-"):
        check(stage[6:],models,teacher)
        return
    manifest=json.loads((base/"inputs/manifest.json").read_bytes())
    pin=manifest[mode]["pin"]
    rows=read_roster(base/"inputs"/mode,pin,mode)
    if stage=="verify":
        print("verified roster",mode,len(rows),pin)
        return
    device=tools.gpu()
    require("A100" in device["name"] and device["cuda"]=="12.4" and
            device["torch"]=="2.6.0+cu124","device type or runtime")
    if stage=="pose":
        pose(rows,pin,assets,models,out,device)
    elif stage=="depth":
        tools.depth(rows,assets,models,pin,out)
    else:
        capture(rows,pin,assets,models,teacher,out,stage,device)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=["pose","depth","verify","check-pose","check-qwen","check-iv",*MODELS])
    p.add_argument("mode",choices=["full","smoke"])
    for k in ("base","assets","models","teacher","out"):
        p.add_argument(k,type=Path)
    main(**vars(p.parse_args()))
