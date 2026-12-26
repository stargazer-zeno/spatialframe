"""Extract option and side scores for matched MQ17 perturbations.

Usage: python -B scripts/mq17_infer.py PLAN MODEL NEW_OUT. One GPU.
Model inputs contain only question text and one independently rendered image.
"""
import argparse
from itertools import islice
import json
import os
from pathlib import Path
import sys
import time

from mq8_data import checked, digest, dump
from mq16_features import TOKENS, PIXELS, REVISIONS
from mq17_data import render, SEED, check


def batches(rows):
    """Use a single source per batch, so padding does not depend on other prompts."""
    stream=render(rows)
    for i,row in enumerate(rows):
        count=2*(1+len(row['masks']))
        check(count in (10,18),'job count')
        items=list(islice(stream,count))
        check(len(items)==count and all(k[0]==i for k,_,_ in items),'alignment')
        yield items[:10]
        if count==18:
            yield items[10:]
    check(next(stream,None) is None,'extra jobs')


def run(plan,path,out):
    import torch
    import numpy as np
    import transformers
    from PIL import __version__ as pil_version
    start = time.monotonic()
    out.mkdir()
    rows = checked(plan,"items.jsonl","seal.json")
    seal = json.loads((plan/"seal.json").read_bytes())
    n = sum(seal["contexts"].values())
    check(seal["code"]==digest(Path(__file__).with_name("mq17_data.py")) and
          seal['seed']==SEED and len(rows)==seal['n'],'inputs')
    assert torch.cuda.device_count()==1 and torch.cuda.mem_get_info()[0]>55*1024**3
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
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
    pro.tokenizer.padding_side="left"
    pro.image_processor.size["shortest_edge"]=PIXELS[0]
    pro.image_processor.size["longest_edge"]=PIXELS[1]
    ids = [pro.tokenizer.encode(t,add_special_tokens=False) for t in TOKENS]
    assert all(len(a)==1 for a in ids) and len({a[0] for a in ids})==len(TOKENS)
    model = cls.from_pretrained(path,local_files_only=True,dtype=torch.bfloat16,
                                attn_implementation="sdpa",device_map={"":"cuda:0"}).eval()
    W = model.get_output_embeddings().weight[[a[0] for a in ids]].float().detach()
    L = model.config.text_config.num_hidden_layers
    depths = [3*L//4,L]
    dump(out/"config.json",dict(model=path.name,revision=rev,torch=torch.__version__,
        transformers=transformers.__version__,python=sys.version.split()[0],pillow=pil_version,
        device=torch.cuda.get_device_name(),host=os.uname().nodename,pid=os.getpid(),
        batch=[10,8],pixels=PIXELS,labels=TOKENS,depths=depths,ids=ids,seed=SEED,
        dtype="bfloat16",attention="sdpa",jobs=digest(plan/"items.jsonl"),code=digest(Path(__file__))))
    h = np.empty((n,2,W.shape[-1]),dtype=np.float16)
    z = np.empty((n,len(ids)),dtype=np.float32)
    template = {"enable_thinking":False} if path.name=="Qwen3.5-4B" else {}
    a=0
    visual=0
    with torch.inference_mode(), (out/"keys.jsonl").open("x") as log:
        for k,items in enumerate(batches(rows)):
            texts=[]
            images=[]
            for key,question,image in items:
                chat=[dict(type="image"),dict(type="text",text=question)]
                texts.append(pro.apply_chat_template([dict(role="user",content=chat)],
                                 tokenize=False,add_generation_prompt=True,**template))
                images.append(image)
                print(json.dumps(key),file=log)
            x=pro(text=texts,images=images,padding=True,return_tensors="pt").to("cuda")
            counts=(x["input_ids"]==model.config.image_token_id).sum(1)
            check(x["attention_mask"][:,-1].all() and (counts>0).all() and
                  torch.equal(counts,x["image_grid_thw"].prod(1)//pro.image_processor.merge_size**2)
                  and (counts==counts[0]).all(),'image token layout')
            visual+=int(counts.sum())
            y=model.model(**x,use_cache=False,output_hidden_states=True)
            check(len(y.hidden_states)==L+1,'layer count')
            last=y.last_hidden_state[:,-1].float()
            b=a+len(items)
            h[a:b]=torch.stack([y.hidden_states[depths[0]][:,-1].float(),last],1).half().cpu().numpy()
            z[a:b]=(last@W.T).cpu().numpy()
            a=b
            del y,x,last
            if k%40==0 or a==n:
                print("contexts",a,n,"seconds",round(time.monotonic()-start,1),flush=True)
    check(a==n and np.isfinite(z).all() and np.isfinite(h).all(),'incomplete output')
    np.save(out/"scores.npy",z)
    np.save(out/"states.npy",h)
    dump(out/"seal.json",dict(n=n,visual=visual,seconds=time.monotonic()-start,
        peak=torch.cuda.max_memory_allocated(),files={s:digest(out/s) for s in
             ("config.json","scores.npy","states.npy","keys.jsonl")}))
    print("sealed",n,depths)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("plan","model","out"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    run(a.plan,a.model,a.out)
