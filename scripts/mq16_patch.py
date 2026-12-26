"""Single-token intervention for MQ16, with image-blind donor assignment.

Run mq16_patch.py RUN LOCAL_MODEL NEW_OUT on one idle CUDA device after
feature extraction. Does not access answers or out-of-fold predictions.
"""
import argparse
from collections import defaultdict
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from mq8_data import IMAGES, checked, digest, dump
from mq16_features import prompt, BATCH, SEED, PIXELS
from mq16_fit import check_archive

ARMS=("base","mid","mid_control","late","late_control")


def donors(rows):
    groups=defaultdict(list)
    for i,r in enumerate(rows):
        groups[(r["question"],tuple(r["options"]))].append(i)
    d=np.full(len(rows),-1,dtype=int)
    for g in groups.values():
        if len(g)>1:
            for a,b in zip(g,g[1:]+g[:1]):
                if rows[a]["sha"]==rows[b]["sha"]:
                    raise ValueError("repeated donor image")
                d[a]=b
    return d


def run(run_dir,path,out):
    import torch
    import transformers
    from PIL import Image
    start=time.monotonic()
    out.mkdir()
    assert torch.cuda.device_count()==1 and torch.cuda.mem_get_info()[0]>55*1024**3
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    plan=run_dir/"plan"
    rows=checked(plan,"public.jsonl","seal.json")
    h,old,cfg,info,_=check_archive(run_dir/path.name,path.name,digest(plan/"public.jsonl"))
    assert cfg["torch"]==torch.__version__ and cfg["transformers"]==transformers.__version__
    d=donors(rows)
    sel=np.flatnonzero(d>=0)
    assert len(sel)==576
    meta=dict(pid=os.getpid(),host=os.uname().nodename,code=digest(Path(__file__)),
              model=path.name,source=digest(run_dir/path.name/"seal.json"),arms=ARMS,seed=SEED)
    dump(out/"config.json",meta)
    pro=transformers.AutoProcessor.from_pretrained(path,local_files_only=True)
    pro.tokenizer.padding_side="left"
    pro.image_processor.size["shortest_edge"]=PIXELS[0]
    pro.image_processor.size["longest_edge"]=PIXELS[1]
    assert [pro.tokenizer.encode(t,add_special_tokens=False) for t in "AB"]==cfg["ids"][:2]
    small=path.name=="Qwen3.5-4B"
    cls=transformers.Qwen3_5ForConditionalGeneration if small else transformers.AutoModelForImageTextToText
    model=cls.from_pretrained(path,local_files_only=True,dtype=torch.bfloat16,
                              attn_implementation="sdpa",device_map={"":"cuda:0"}).eval()
    layers=model.model.language_model.layers
    assert len(layers)==cfg["depths"][-1]
    w=model.get_output_embeddings().weight[[i[0] for i in cfg["ids"][:2]]].float().detach()
    scores=np.zeros((len(ARMS),len(rows),2),dtype=np.float32)
    relative=np.zeros((2,len(rows)),dtype=np.float32)
    energy=np.zeros_like(relative)
    check=np.zeros_like(relative)
    total=0
    with torch.inference_mode():
        for a in range(0,len(rows),BATCH):
            use=np.flatnonzero(d[a:a+BATCH]>=0)
            if not len(use):
                continue
            ii=use+a
            loc=torch.as_tensor(use,device="cuda")
            frames,texts=[],[]
            for r in rows[a:a+BATCH]:
                b=(IMAGES/"images"/r["name"]).read_bytes()
                assert sha256(b).hexdigest()==r["sha"]
                with Image.open(BytesIO(b)) as im:
                    frames.append(im.convert("RGB"))
                c=[dict(type="image"),dict(type="text",text=prompt(r,"native"))]
                texts.append(pro.apply_chat_template([dict(role="user",content=c)],tokenize=False,
                             add_generation_prompt=True,**({"enable_thinking":False} if small else {})))
            x=pro(text=texts,images=frames,padding=True,return_tensors="pt").to("cuda")
            assert x["attention_mask"][:,-1].all()
            for j,mode in enumerate(ARMS):
                calls=[]
                def replace(module,args,kwargs):
                    state=args[0] if args else kwargs["hidden_states"]
                    source=torch.as_tensor(h[0,ii,k],device="cuda").float()
                    donor=torch.as_tensor(h[0,d[ii],k],device="cuda").float()
                    initial=state[loc,-1].float()
                    norm=lambda z: z.norm(dim=-1)
                    err=norm(initial-source)/norm(source).clamp_min(1e-12)
                    assert err.max()<.05,("hidden-state replay mismatch",float(err.max()))
                    change=donor-initial
                    control=mode.endswith("control")
                    replacement=(initial+change.roll(change.shape[-1]//2,-1)) if control else donor
                    mod=state.clone()
                    mod[loc,-1]=replacement.to(state.dtype)
                    ratio=norm(mod[loc,-1].float()-initial)/norm(change).clamp_min(1e-12)
                    if control:
                        check[k,ii]=ratio.cpu().numpy()
                    else:
                        relative[k,ii]=err.cpu().numpy()
                        energy[k,ii]=norm(change).cpu().numpy()
                    calls.append(1)
                    if args:
                        return (mod,*args[1:]),kwargs
                    return args,dict(kwargs,hidden_states=mod)
                hook=None
                if j:
                    k=(j-1)//2
                    hook=layers[cfg["depths"][k]].register_forward_pre_hook(replace,with_kwargs=True)
                try:
                    y=model.model(**x,use_cache=False,output_hidden_states=True)
                    scores[j,ii]=(y.last_hidden_state[loc,-1].float()@w.T).cpu().numpy()
                    del y
                finally:
                    if hook:
                        hook.remove()
                assert len(calls)==int(j>0)
                total+=BATCH
            if a%(BATCH*10)==0:
                print(a+BATCH,"rows seen",round(time.monotonic()-start,1),flush=True)
    assert np.isfinite(scores).all() and (energy[:,sel]>0).all()
    np.savez(out/"intervention.npz",scores=scores[:,sel],selected=sel,donor=d[sel],
             relative=relative[:,sel],energy=energy[:,sel],norm_ratio=check[:,sel])
    dump(out/"seal.json",dict(files={f:digest(out/f) for f in ("config.json","intervention.npz")},
        contexts=total,n=len(sel),elapsed=time.monotonic()-start,peak=torch.cuda.max_memory_allocated()))
    print("sealed",len(sel),total)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("run","model","out"):
        p.add_argument(key,type=Path)
    args=p.parse_args()
    run(args.run,args.model,args.out)
