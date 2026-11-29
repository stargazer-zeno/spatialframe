"""Run one full, matched language-LoRA development comparison. Invoke with a new output directory.

Uses all 2247 train items once per arm. Freeze visual routes and Agent logits,
compare final checkpoints only, and score after both blind development outputs exist.
"""
import json
from pathlib import Path
import sys
import time

import numpy as np
from safetensors.torch import load_file
import native_language_update as smoke

d,t,shared=smoke.d,smoke.t,smoke.shared


def copy_start(model,path,name):
    import torch
    model.load_adapter(str(path),adapter_name=name,is_trainable=True)
    model.set_adapter(name);model.eval()
    params=dict(model.named_parameters())
    active={k:p for k,p in params.items() if p.requires_grad}
    d.check(len(active)==112 and all("lora_" in k and "."+name+"." in k and "visual" not in k for k in active),"LoRA scope")
    with torch.no_grad():
        for k,p in active.items():
            src=params[k.replace("."+name+".",".default.")]
            p.data=src.detach().to(dtype=torch.float32).clone()
            d.check(torch.equal(p,src),"Incorrect SFT initialization")
    return active


def make_views(items,rows):
    out=[]
    for i,r in zip(items,rows,strict=True):
        d.check(i["id"]==r["id"],"Order mismatch")
        smoke.validated_pixels(i)
        out.append(dict(image=i["observation"] if r["available"] else i["image"],crop=i["crop"] if r["available"] else None,
                        options=i["options"],question=i["question"]))
    return out


def run(out,seed=None):
    import torch
    out.mkdir(exist_ok=False,parents=True)
    seed=shared.SEEDS[0] if seed is None else seed
    d.check(seed in shared.SEEDS,"Unrecognized upstream SFT seed")
    source=Path(d.load(t.J/"resources.json")["run"])
    path=source/str(seed)/"train_features.json"
    d.check(d.sha(path)==d.load(path.parent/"chain_freeze.json")["train_features"],"Feature binding")
    weights=d.load(t.j.OLD/"protocol.json")["weights"]
    a=next(v for v in weights["adapters"] if v["seed"]==seed)
    adapter=Path(a["adapter"])
    d.check(d.sha(adapter)==a["sha256"] and d.sha(adapter.parent/"adapter_config.json")==a["adapter_config_sha256"],"Checkpoint identity")
    train=t.j.public_rows(t.j.OLD,"train");dev=t.j.public_rows(t.j.OLD,"dev")
    d.check(not {r["source_group"] for r in train}.intersection(r["source_group"] for r in dev),"Source overlap")
    order=np.random.default_rng(seed).permutation(len(train)).tolist()
    d.immutable(out/"protocol.json",dict(code=d.sha(__file__),source=d.sha(path),adapter=a["sha256"],seed=seed,order=order,
        train=len(train),development=len(dev),epoch=1,updates=(len(train)+7)//8,batch=8,peak_lr=1e-5,warmup=8,weight_decay=0.,clip=1.,
        readout="frozen Agent plus change in original option scores for fixed view",objectives=["exact expected answer correctness","cross entropy"],official=False))
    tr=d.load(path);ev=t.j.joint.evidence_map(t.j.DEV_PUBLIC/"public_evidence.json",dev,"dev",d.load(source/"study_freeze.json")["assets"]["development_public_sha256"])
    dr=d.rows_for(dev,t.j.score_rows(t.j.OLD,"dev",dev,seed),ev,seed)
    vt,vd=make_views(train,tr),make_views(dev,dr)
    y=shared.targets(train,"train")
    model,proc,gpu=smoke.load_new_model(weights["base"],adapter.parent)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
    copy_start(model,adapter.parent,"reference_copy")
    start=time.monotonic()
    ref=[]
    for v in vt:
        ref.append(smoke.forward(model,proc,v).detach().cpu().tolist())
    with torch.no_grad():rd=[smoke.forward(model,proc,v).tolist() for v in vd]
    d.immutable(out/"reference.json",dict(train=ref,dev=rd,gpu=gpu))
    for arm in ("RL","CE"):
        name=arm.lower()+"_pair";ps=copy_start(model,adapter.parent,name)
        optimizer=torch.optim.AdamW(ps.values(),lr=1e-5,weight_decay=0.)
        dest=out/arm;dest.mkdir();steps=(len(order)+7)//8
        with (dest/"updates.jsonl").open("x",buffering=1) as log:
            for j in range(steps):
                ix=order[8*j:8*j+8];losses=[]
                optimizer.zero_grad(set_to_none=True)
                for i in ix:
                    z=smoke.forward(model,proc,vt[i]);base=z.new_tensor(tr[i]["base_logits"])
                    diff=z-z.new_tensor(ref[i])
                    if not j:d.check(float(diff.detach().abs().max())==0,"Unequal inputs at initialization")
                    lp=(base+diff).log_softmax(0)[int(y[i])]
                    loss=-lp.exp() if arm=="RL" else -lp
                    (loss/len(ix)).backward();losses.append(float(loss.detach()))
                lr=1e-5*min((j+1)/8,(steps-j)/(steps-8));optimizer.param_groups[0]["lr"]=lr
                norm=float(torch.nn.utils.clip_grad_norm_(ps.values(),1.,error_if_nonfinite=True));optimizer.step()
                log.write(json.dumps(dict(step=j+1,items=ix,loss=np.mean(losses),norm=norm,lr=lr))+"\n")
        model.save_pretrained(dest,selected_adapters=[name])
        file=dest/name/"adapter_model.safetensors"
        reload_name=name+"_replay";model.load_adapter(str(dest/name),adapter_name=reload_name,is_trainable=False)
        model.set_adapter(reload_name);model.eval();disk=load_file(str(file))
        rp={k:p for k,p in model.named_parameters() if "."+reload_name+"." in k}
        d.check(len(rp)==len(ps)==len(disk),"Unexpected saved tensors")
        with torch.no_grad():
            for k,p in rp.items():
                p.data=disk[k.replace("."+reload_name+".",".")].to(device=p.device,dtype=torch.float32)
                d.check(torch.equal(p,ps[k.replace("."+reload_name+".","."+name+".")]),"Reload mismatch")
            predictions=[]
            for v,r,z0 in zip(vd,dr,rd,strict=True):
                z=smoke.forward(model,proc,v).cpu().numpy()
                logits=np.array(r["base_logits"])+(z-np.asarray(z0))
                predictions.append(dict(id=r["id"],agent=r["agent"],single=r["single"],answer=t.j.old.evidence.choose(logits,v["options"])))
        d.immutable(dest/"dev_predictions.json",predictions)
        d.immutable(dest/"freeze.json",dict(predictions=d.sha(dest/"dev_predictions.json"),adapter=d.sha(file),updates=steps))
    gold=shared.targets(dev,"dev");summary={}
    for arm in ("RL","CE"):
        p=out/arm/"dev_predictions.json";d.check(d.sha(p)==d.load(p.parent/"freeze.json")["predictions"],"Changed predictions")
        rr=d.load(p);d.check([r["id"] for r in rr]==[r["id"] for r in dev],"Missing predictions")
        baseline=np.array([r["agent"] for r in rr]);pred=np.array([r["answer"] for r in rr])
        summary[arm]=dict(n=len(gold),agent=int(sum(baseline==gold)),correct=int(sum(pred==gold)),
                         fixed=int(sum((pred==gold)&(baseline!=gold))),harmed=int(sum((pred!=gold)&(baseline==gold))))
    d.immutable(out/"metrics.json",dict(arms=summary,gpu=gpu,seconds_after_load=time.monotonic()-start))


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("--seed",type=int,choices=shared.SEEDS,default=shared.SEEDS[0])
    args=parser.parse_args()
    run(args.out,args.seed)
