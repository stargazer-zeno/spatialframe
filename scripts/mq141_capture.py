"""One frozen model per GPU process for MQ141. Only raw scores are produced.

python -B scripts/mq141_capture.py q4|q8|iv ASSETS MODELS MQ8 INPUTS PIN RUN
Each unique visible input gets one forward, never a second diagnostic call.
"""
import argparse
import json
from pathlib import Path
import time
import numpy as np

from mq8_data import digest,dump,read
from mq77_inputs import seal
from mq77_policy import require
import mq91_backend as iv
from mq140_tokens import letter_tokens
from mq141_inputs import MODELS
from mq141_preflight import frozen
from mq141_tools import gpu,close
import mq141_requests as req


def project(hidden,head):
    import torch
    return torch.cat([hidden@head[:10].T,hidden@head[10:].T],dim=1)


def qwen(key,teacher,models):
    import torch,transformers
    from mq34_vlm import settings,processor
    from mq57_capture import batch
    cfg=settings(teacher,key)
    require(cfg["dtype"]=="bfloat16" and cfg["attention"]=="sdpa","Qwen settings")
    torch.manual_seed(cfg["seed"])
    pro=processor(models,cfg)
    require(letter_tokens(pro.tokenizer)==[32,33,34,35],"letters")
    ids=cfg["ids"]+[34,35]
    cls=transformers.Qwen3_5ForConditionalGeneration if key=="q4" else transformers.AutoModelForImageTextToText
    model=cls.from_pretrained(models/cfg["model"],dtype=torch.bfloat16,local_files_only=True,
                              attn_implementation="sdpa",device_map={"":"cuda:0"}).eval()
    head=model.get_output_embeddings().weight[ids].float().detach()

    def call(pics,items):
        payload=[(pics[x["view"]],x["spec"]["text"]) for x in items]
        scores,tokens,padded,calls=[],[],0,0
        for j in range(0,len(payload),cfg["batch"]):
            pack=batch(pro,payload[j:j+cfg["batch"]])
            require(bool(pack["attention_mask"][:,-1].all()),"left padding")
            tokens.extend(pack["attention_mask"].sum(1).tolist())
            padded+=pack["input_ids"].numel()
            hidden=model.model(**pack.to("cuda"),use_cache=False).last_hidden_state[:,-1].float()
            scores.extend(project(hidden,head).cpu().tolist())
            calls+=1
        return scores,tokens,dict(padded=padded,calls=calls,tiles=0,encoded_views=len(items))

    return call,dict(ids=ids,**{k:cfg[k] for k in ("revision","seed","batch","thinking","pixels","attention","dtype")})


def intern(models):
    import torch,transformers
    require(transformers.__version__=="4.57.3" and torch.__version__=="2.6.0+cu124","IV environment")
    folder=models/"InternVL3.5-8B"
    torch.manual_seed(iv.SEED)
    iv.verify(folder)
    tok=iv.tokenizer(folder)
    require(letter_tokens(tok)==[32,33,34,35],"letters")
    model=iv.local_model(folder)
    columns=iv.TOKENS+[34,35]
    lm=model.language_model

    def call(pics,items):
        views=list(pics)
        px=iv.tensors(list(pics.values()))
        n=len(px)//len(views)
        ids=[iv.text_ids(tok,model.conv_template,x["spec"]["text"],n) for x in items]
        lengths=list(map(len,ids))
        require(1<=n<=13 and max(lengths)<4096 and all(x.count(iv.CONTEXT)==256*n for x in ids),
                "tile count")
        visual=model.extract_feature(px)
        require(tuple(visual.shape)==(len(px),256,4096),"image embedding")
        visual=visual.reshape(len(pics),n*256,4096)
        b=16384//max(lengths)
        scores,padded,calls=[],0,0
        for j in range(0,len(items),b):
            group=ids[j:j+b]
            pad=max(map(len,group))
            x=torch.tensor([[tok.pad_token_id]*(pad-len(t))+t for t in group],device="cuda")
            mask=(x!=tok.pad_token_id).long()
            pos=(mask.cumsum(1)-1).clamp_min(0)
            emb=lm.get_input_embeddings()(x).clone()
            slots=[views.index(q["view"]) for q in items[j:j+b]]
            emb[x==iv.CONTEXT]=visual[slots].reshape(-1,emb.shape[-1])
            out=lm(inputs_embeds=emb,attention_mask=mask,position_ids=pos,use_cache=False,
                   return_dict=True,logits_to_keep=1)
            scores.extend(out.logits[:,-1,columns].float().cpu().tolist())
            calls+=1
            padded+=x.numel()
        return scores,lengths,dict(calls=calls,tiles=n,padded=padded,encoded_views=len(pics))

    return call,dict(ids=columns,seed=iv.SEED,revision=iv.REVISION,batch_tokens=16384,template="internvl2_5")


def capture(row,items,assets,key,call):
    jobs=req.jobs(row,items,key,req.image(assets,row))
    pics=req.materialize(assets,row,jobs)
    unique=jobs["unique"]
    start=time.monotonic()
    z,n,bill=call(pics,list(unique.values()))
    elapsed=time.monotonic()-start
    require(np.shape(z)==(len(unique),12) and np.isfinite(z).all() and min(n)>0 and
            bill["calls"]>0 and bill["padded"]>=sum(n),"capture integrity")
    packets={k:dict(scores=v,tokens=t,tiles=bill["tiles"]) for k,v,t in zip(unique,z,n,strict=True)}
    return dict(uid=row["uid"],jobs=jobs,packets=packets,bill=bill,seconds=elapsed)


def main(key,assets,models,teacher,src,pin,run):
    import torch,transformers
    cfg=gpu()
    rows=frozen(src,pin)
    root=run/key
    root.mkdir()
    data=run/"observed"
    binding=digest(data/"seal.json")
    require(seal(data,binding)["sample"]==pin,"observations")
    start=time.monotonic()
    call,params=intern(models) if key=="iv" else qwen(key,teacher,models)
    dump(root/"config.json",dict(**cfg,**params,key=key,transformers=transformers.__version__))
    with (root/"raw.jsonl").open("x") as f,torch.inference_mode():
        for row,r in zip(rows,read(data/"data.jsonl"),strict=True):
            require(row["uid"]==r["uid"],"wrong observation")
            packet=capture(row,r["items"],assets,key,call)
            print(json.dumps(packet,allow_nan=False),file=f,flush=True)
    close(root,dict(sample=pin,observed=binding,seconds=time.monotonic()-start,
          peak_bytes=torch.cuda.max_memory_allocated(),code=digest(Path(__file__))))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("key",choices=MODELS)
    for k in ("assets","models","teacher","src","pin","run"):
        p.add_argument(k,type=str if k=="pin" else Path)
    main(**vars(p.parse_args()))
