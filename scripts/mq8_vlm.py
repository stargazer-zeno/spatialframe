"""Frozen original, cyclic, visual and anonymous marker probes. No train/eval gold.

Run on one free CUDA device: python -B scripts/mq8_vlm.py RUN MODEL NEW_DIR
or add --external for contact data, --identity-only for anonymous paired-view data.
The output directory receives raw scores and per-image features for supervised probes.
"""
import argparse
from hashlib import sha256
import io
import json
import math
import os
from pathlib import Path
import sys
import time
from mq8_data import checked, digest, dump

CLASSES = ("A","B","Left","left","Right","right","Red","red","Blue","blue")
WORDS = "Answer with one word indicating the person's anatomical side."
COLORS = ("#ff1818","#1840ff")


def tag(image, points, swap):
    from PIL import ImageDraw
    img = image.copy()
    draw = ImageDraw.Draw(img)
    d = math.dist(*points)
    r = min(.40*d,max(5,.04*min(img.size)))
    for i,(x,y) in enumerate(points):
        rect=(x-r,y-r,x+r,y+r)
        draw.ellipse(rect, outline="white",width=max(2,int(.36*r)))
        draw.ellipse(rect, outline=COLORS[i^swap],width=max(1,int(.28*r)))
    return img


def requests(rows, regions, i, external):
    item=rows[i]
    name=item['id']
    if not external:
        for rot in range(2):
            options=[letter+item["options"][idx^rot][1:] for idx,letter in enumerate("AB")]
            yield "choice"+str(rot),i,"\n".join([item["question"],*options,
                                                   "Answer with the option letter only."]),None
        for shift in range(4):
            yield "word"+str(shift),(i+shift*len(rows)//4)%len(rows),item["question"]+"\n"+WORDS,None
    if regions[name]:
        if external:
            q="Which marked hand is in contact with the "+item["object"]+"?"
        else:
            q=item["question"]
        for rot in range(2):
            for kind,question in [("act",q),("idn","Which marked hand is the person's own anatomical left hand?")]:
                prompt=question+"\nIdentify the hand by the color of the ring on it. Respond with a single color word."
                yield kind+str(rot),i,prompt,rot


def identity_requests(i):
    q = "Which marked hand is the person's own anatomical left hand?"
    for rot in range(2):
        prompt = q+"\nIdentify the hand by the color of the ring on it. Respond with a single color word."
        yield "idn"+str(rot),i,prompt,rot


def run(root,model_path,out,batch,external,identity_only=False):
    import torch
    import numpy as np
    import transformers
    from PIL import Image
    start=time.monotonic()
    out.mkdir()
    rows=checked(root,"public.jsonl","inputs.seal.json")
    regions={r["id"]:r["points"] for r in checked(root,"regions.jsonl","pose.seal.json")}
    assert len(rows)==len(regions) and all(r['id'] in regions for r in rows)
    assert not (identity_only and external)
    assert all(set(r)==({'id','image','sha'} if identity_only else
                         {'id','object','image','sha'} if external else
                         {'id','image','fold','sha','question','options','group'}) for r in rows)
    assert torch.cuda.device_count()==1 and "A100" in torch.cuda.get_device_name()
    torch.set_num_threads(2)
    torch.manual_seed(20261225)
    images=[]
    for r in rows:
        raw=Path(r['image']).read_bytes()
        if sha256(raw).hexdigest()!=r['sha']:
            raise ValueError("image drift")
        images.append(raw)
    pro=transformers.AutoProcessor.from_pretrained(model_path,local_files_only=True)
    pro.tokenizer.padding_side="left"
    for key,val in [("shortest_edge",65536),("longest_edge",524288)]:
        pro.image_processor.size[key]=val
    ids=[pro.tokenizer.encode(t,add_special_tokens=False) for t in CLASSES]
    assert all(len(s)==1 for s in ids) and len(set(x[0] for x in ids))==len(ids)
    ids=[x[0] for x in ids]
    cls=transformers.AutoModelForImageTextToText
    if model_path.name=="Qwen3.5-4B":
        cls=transformers.Qwen3_5ForConditionalGeneration
        rev=json.loads(Path('artifacts/paired_diagnostic_v2/model_manifest.json').read_bytes())['resolved_revision']
    else:
        assert model_path.name=="Qwen3-VL-8B-Instruct"
        meta=json.loads((model_path/'.download/final-audit.json').read_bytes())
        assert meta['result']=='PASS'
        rev=meta['revision']
    hashes={p.name:digest(p) for p in model_path.iterdir() if p.name in (
        'config.json','chat_template.jinja','chat_template.json','model.safetensors.index.json',
        'preprocessor_config.json','tokenizer.json')}
    config=dict(code={p:digest(Path(__file__).parent/p) for p in ('mq8_data.py','mq8_vlm.py')},
                model=model_path.name,revision=rev,metadata=hashes,labels=CLASSES,ids=ids,
                external=external,torch=torch.__version__,transformers=transformers.__version__,
                cuda=torch.version.cuda,python=sys.version,device=torch.cuda.get_device_name(),
                batch=batch,pid=os.getpid(),seed=20261225,host=os.uname().nodename,
                public=digest(root/'public.jsonl'),regions=digest(root/'regions.jsonl'),
                pixels=[65536,524288],attention="sdpa",dtype="bfloat16",thinking=False)
    if identity_only:
        config["identity_only"]=True
    dump(out/"config.json",config)
    print('loading',config["model"],rev,len(rows),flush=True)
    model=cls.from_pretrained(model_path,local_files_only=True,dtype=torch.bfloat16,
                               attn_implementation='sdpa',device_map={'':'cuda:0'}).eval()
    params=model.get_output_embeddings().weight[ids].float().detach()
    workload=[(i,*job) for i in range(len(rows)) for job in (
        identity_requests(i) if identity_only else requests(rows,regions,i,external))]
    print("forward",len(workload),round(time.monotonic()-start,1),flush=True)
    shapes=([len(rows),params.shape[1]])
    pools={k:np.zeros(shapes,dtype=np.float32) for k in ('word0','act0','idn0') if not external or k!='word0'}
    if identity_only:
        pools={"idn0":pools["idn0"]}
    first=time.monotonic()
    with torch.inference_mode(),(out/"logits.jsonl").open("x") as f:
        for offset in range(0,len(workload),batch):
            chunk=workload[offset:offset+batch]
            inputs,frames=[],[]
            for i,mode,j,prompt,color in chunk:
                im=Image.open(io.BytesIO(images[j])).convert("RGB")
                if color is not None:
                    im=tag(im,regions[rows[i]["id"]],color)
                frames.append(im)
                message=[dict(role="user",content=[dict(type="image"),dict(type="text",text=prompt)])]
                inputs.append(pro.apply_chat_template(message,tokenize=False,add_generation_prompt=True,
                                                      enable_thinking=False))
            data=pro(text=inputs,images=frames,padding=True,return_tensors="pt").to("cuda")
            assert data["attention_mask"][:,-1].all()
            hidden=model.model(**data,use_cache=False).last_hidden_state[:,-1].float()
            scores=hidden @ params.T
            assert torch.isfinite(scores).all()
            z=hidden.cpu().numpy()
            for (i,mode,j,prompt,_),h,v in zip(chunk,z,scores.cpu().tolist()):
                if mode in pools:
                    pools[mode][i]=h
                rec=dict(id=rows[i]['id'],view=mode,image_id=rows[j]['id'],scores=v,
                         prompt_sha=sha256(prompt.encode()).hexdigest())
                print(json.dumps(rec),file=f)
            if offset%(batch*25)==0:
                f.flush()
                print(offset+len(chunk),len(workload),round(time.monotonic()-first,2),flush=True)
    files=['logits.jsonl','config.json']
    if pools:
        np.savez(out/'features.npz',**pools,ids=[r['id'] for r in rows])
        files.append('features.npz')
    seal=dict(n=len(rows),inputs=len(workload),files={s:digest(out/s) for s in files},
              inference_seconds=time.monotonic()-first,total_seconds=time.monotonic()-start,
              peak_bytes=torch.cuda.max_memory_allocated())
    dump(out/"seal.json",seal)
    print('sealed',out,seal,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    parser.add_argument("model",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--batch",type=int,default=4)
    parser.add_argument("--external",action="store_true")
    parser.add_argument("--identity-only",action="store_true")
    a=parser.parse_args()
    run(a.run,a.model,a.output,a.batch,a.external,a.identity_only)
