"""Single-card numerical diagnostics for a frozen set of InternVL training inputs.

python -B scripts/mq144_probe.py MQ141 GPU_RUN INPUTS ASSETS MODEL_DIR NEW
Use only the saved visual jobs, with no new tool call, label, or submission.
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import time

from mq8_data import digest,dump
from mq77_inputs import load,seal
from mq77_policy import require
from mq91_backend import SEED,CONTEXT,local_model,text_ids,tokenizer,tensors
from mq141_tools import gpu,close
from mq143_slots import columns
from mq144_inputs import PLAN,REVIEW,REVISIONS,layouts,capture,req

INPUTS="6327f1808605afaea88ea7e1162deec99cfa0cca40be1f20f373365d43480510"


def checksum(x):
    import torch
    raw=x.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()
    return sha256(raw).hexdigest()


def project(hidden,native,weights):
    """The model has already made its full-vocabulary BF16 projection."""
    import torch
    require(hidden.dtype==native.dtype==torch.bfloat16 and weights.dtype==torch.float32 and
            native.shape==(len(hidden),12) and weights.shape==(12,hidden.shape[1]),"readout dimensions")
    fp=hidden.float()@weights.T
    rounded=fp.bfloat16()
    reference=hidden.cpu().double()@weights.cpu().double().T
    require(torch.isfinite(native).all() and torch.isfinite(fp).all(),"nonfinite output")
    return [dict(native=x.float().tolist(),fp=y.tolist(),rounded=z.float().tolist(),hidden=checksum(h),
                 error=(y.cpu().double()-r).abs().max().item())
            for h,x,y,z,r in zip(hidden,native,fp,rounded,reference,strict=True)]


def forward(lm,tok,ids,slots,visual,indices,pad,weights):
    import torch
    group=[ids[j] for j in indices]
    require(max(map(len,group))<=pad and pad*len(group)<=16384,"language batch size")
    tokens=torch.tensor([[tok.pad_token_id]*(pad-len(v))+v for v in group],device=visual.device)
    mask=(tokens!=tok.pad_token_id).long()
    pos=(mask.cumsum(1)-1).clamp_min(0)
    require(mask.sum(1).tolist()==list(map(len,group)),"mask")
    emb=lm.get_input_embeddings()(tokens).clone()
    emb[tokens==CONTEXT]=visual[[slots[j] for j in indices]].reshape(-1,emb.shape[-1])
    seen=[]
    def remember(module,args):
        x,=args
        require(x.shape==(len(group),1,weights.shape[1]),"final position")
        seen.append(x[:,0,:].detach())
    handle=lm.lm_head.register_forward_pre_hook(remember)
    try:
        result=lm(inputs_embeds=emb,attention_mask=mask,position_ids=pos,use_cache=False,
                  return_dict=True,logits_to_keep=1)
    finally:
        handle.remove()
    require(len(seen)==1 and lm.lm_head.bias is None,"language head")
    return project(seen[0],result.logits[:,-1,columns("iv")],weights)


def schedule(lengths,n,execute):
    """Reuse exactly equal calls within a single visual condition only."""
    cache={}
    output={}
    for mode,groups in layouts(lengths,n).items():
        values=[]
        for indices,pad in groups:
            key=(indices,pad)
            if key not in cache:
                cache[key]=execute(indices,pad)
            require(len(cache[key])==len(indices),"batch outputs")
            values.extend(cache[key])
        output[mode]=values if mode=="mixed" else values[:n]
    return output


def probe(row,source,record,assets,model,tok,weights):
    import torch
    jobs=source["jobs"]
    pics=req.materialize(assets,row,jobs)
    keys=record["keys"]
    views=list(pics)
    require(views==record["views"] and list(jobs["unique"])==keys,"visual and prompt order")
    px=tensors(list(pics.values()))
    n=record["tiles"]
    require(len(px)==n*len(views),"tiles")
    ids=[text_ids(tok,model.conv_template,jobs["unique"][k]["spec"]["text"],n) for k in keys]
    slots=[views.index(jobs["unique"][k]["view"]) for k in keys]
    lengths=list(map(len,ids))
    require(lengths==record["lengths"] and all(v.count(CONTEXT)==256*n for v in ids),"prompt")
    vis=model.extract_feature(px).reshape(len(pics),n*256,4096)
    bill=Counter(visual_batches=1,tiles=len(px))
    def run(features):
        def step(indices,pad):
            bill["batches"]+=1
            bill["inputs"]+=len(indices)
            bill["padded"]+=len(indices)*pad
            return forward(model.language_model,tok,ids,slots,features,indices,pad,weights)
        return schedule(lengths,record["n"],step)
    joint=run(vis)
    first=vis[0]
    if len(views)>1:
        bill["visual_batches"]+=1
        bill["tiles"]+=n
        single=model.extract_feature(px[:n]).reshape(n*256,4096)
        replacement=vis.clone()
        replacement[0]=single
        isolated=run(replacement)
    else:
        single=first
        isolated=joint
    return dict(uid=row["uid"],bill=bill,joint=joint,isolated=isolated,views=len(views),
                visual_hashes=[checksum(first),checksum(single)],
                visual_abs=(first.float()-single.float()).abs().max().item())


def main(base,run,src,assets,folder,out):
    import torch,transformers
    config=gpu()
    require(torch.__version__=="2.6.0+cu124" and transformers.__version__=="4.57.3","environment")
    rows,raw=capture(base,run)
    meta=seal(src,INPUTS)
    require(meta["review"]==REVIEW and meta["plan"]==digest(PLAN),"plan")
    records=load(src/"rows.json")
    require(len(records)==21,"frozen denominator")
    out.mkdir()
    dump(out/"config.json",dict(**config,revision=REVISIONS["iv"],seed=SEED,ids=columns("iv"),
                                transformers=transformers.__version__,attention="sdpa"))
    torch.manual_seed(SEED)
    start=time.monotonic()
    tok=tokenizer(folder)
    require([tok.encode(s,add_special_tokens=False) for s in "CD"]==[[34],[35]],"C/D")
    model=local_model(folder)
    weights=model.language_model.lm_head.weight[columns("iv")].detach().float()
    torch.cuda.synchronize()
    loaded=time.monotonic()
    print("loaded",loaded-start,flush=True)
    with (out/"raw.jsonl").open("x") as f, torch.inference_mode():
        for i,(row,z,r) in enumerate(zip(rows,raw,records,strict=True)):
            require(row["uid"]==z["uid"]==r["uid"],"sample order")
            item=probe(row,z,r,assets,model,tok,weights)
            print(json.dumps(item,allow_nan=False),file=f,flush=True)
            print("processed",i+1,"of",len(rows),"time",round(time.monotonic()-loaded,3),flush=True)
    close(out,dict(inputs=INPUTS,code=digest(Path(__file__)),seconds=time.monotonic()-start,
                   load_seconds=loaded-start,peak_allocated=torch.cuda.max_memory_allocated()))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("base","run","src","assets","folder","out"):
        parser.add_argument(name,type=Path)
    main(**vars(parser.parse_args()))
