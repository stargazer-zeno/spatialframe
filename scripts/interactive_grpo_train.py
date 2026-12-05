"""Run paired GRPO and supervised LoRA updates on native visual questions.

Usage: interactive_grpo_train.py RUN refs|grpo|ce SEED [--smoke]. The frozen
reference cache, independent adapters, per-batch resumable state and traces live in RUN.
CUDA_VISIBLE_DEVICES must name exactly one available physical GPU UUID.
"""
import argparse
from collections import defaultdict
import math
import os
from pathlib import Path
import random
import subprocess
import time

import torch
from interactive_grpo_data import CHAINS, SFT, WEIGHT, base, put
from native_answer_rl import forward
from native_semantic_evidence import observation
from unified_native_sft import route_prompt


def load_model(adapter, train):
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor
    uuid = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    busy = subprocess.check_output(["nvidia-smi","--query-compute-apps=gpu_uuid","--format=csv,noheader"],text=True).splitlines()
    free = dict(line.split(", ") for line in subprocess.check_output(
        ["nvidia-smi","--query-gpu=uuid,memory.free","--format=csv,noheader,nounits"],text=True).splitlines())
    if uuid not in free or uuid in busy or int(free[uuid])<12000:
        raise RuntimeError(f"Assigned GPU unavailable: {uuid}")
    cfg=base.load(Path("reports/native_sft_val_v1/protocol.json"))
    proc=AutoProcessor.from_pretrained(cfg["base"],local_files_only=True)
    proc.image_processor.max_pixels=cfg["max_pixels"]
    proc.image_processor.size["longest_edge"]=cfg["max_pixels"]
    assert [proc.tokenizer.encode(c,add_special_tokens=False) for c in "ABCD"]==cfg["token_ids"]
    model=AutoModelForImageTextToText.from_pretrained(cfg["base"],local_files_only=True,
        dtype=torch.bfloat16,device_map={"":0},attn_implementation="sdpa")
    model=PeftModel.from_pretrained(model,adapter,is_trainable=train)
    if train:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
        model.enable_input_require_grads()
        model.train()
    else:
        model.eval()
    return model,proc


def view(row,state):
    public={k:row[k] for k in ("image","question","options")}
    if state=="route":
        return route_prompt(public)
    if state=="marked" and row["observation"]:
        return dict(public,image=row["observation"],crop=row["crop"])
    return public


def chosen_rows(rows,seed,smoke):
    rows=sorted(rows,key=lambda r:r["id"])
    rng=random.Random(20261209 if smoke else seed)
    rng.shuffle(rows)
    if not smoke:
        return rows
    strata=defaultdict(list)
    for r in rows:
        strata[r["category"],len(r["options"]),bool(r["observation"])].append(r)
    result=[]
    while len(result)<32:
        for key in sorted(strata):
            if strata[key] and len(result)<32:
                result.append(strata[key].pop())
    rng.shuffle(result)
    return result


def ref_binding(manifest):
    return dict(initial=WEIGHT, inputs=manifest, scoring=base.sha(Path("scripts/native_answer_rl.py")),
                engine=base.sha(Path(__file__)))


def reference(run,rows,manifest,split="train"):
    folder=run/"refs"/split
    binding=ref_binding(manifest)
    if (folder/"binding.json").exists():
        assert base.load(folder/"binding.json")==binding
    else:
        put(folder/"binding.json",binding)
    pending=[x for x in rows if not (folder/(x["id"]+".json")).exists()]
    if not pending:
        return
    model,proc=load_model(SFT,False)
    with torch.inference_mode():
        for i,x in enumerate(pending):
            assert base.sha(Path(x["image"]))==x["image_sha256"]
            observation(x)
            states=["route","direct"]+(["marked"] if x["observation"] else [])
            logits={s:forward(model,proc,view(x,s)).tolist() for s in states}
            put(folder/(x["id"]+".json"),logits)
            if (i+1)%100==0:
                print(split,"reference",i+1,"/",len(pending),flush=True)


def anchor(raw,frozen,choice):
    offset=torch.zeros_like(raw)
    offset[choice]=1
    return ((raw-raw.new_tensor(frozen)+offset)/.8).log_softmax(0)


def shaped_reward(correct, move, direct, asked, y):
    unique=(direct==y)!=(asked==y)
    return float(correct)*(1+.10*int(unique and (asked if move else direct)==y))


def policy(model,proc,x,ref,state,default):
    return anchor(forward(model,proc,view(x,state)),ref[state],default)


def answer_state(x,move):
    return "marked" if move and x["observation"] else "direct"


@torch.no_grad()
def rollout(model,proc,x,ref,defaults,y,rng):
    parent,direct,asked=defaults
    route=policy(model,proc,x,ref,"route",parent)
    moves=torch.multinomial(route.exp().cpu(),8,True,generator=rng).tolist()
    picks=[None]*8
    old=[None]*8
    for move in sorted(set(moves)):
        ids=[i for i,m in enumerate(moves) if m==move]
        lp=policy(model,proc,x,ref,answer_state(x,move),asked if move else direct)
        sample=torch.multinomial(lp.exp().cpu(),len(ids),True,generator=rng).tolist()
        for i,a in zip(ids,sample,strict=True):
            picks[i]=a
            old[i]=[route[move].item(),lp[a].item()]
    correct=[int(a==y) for a in picks]
    rewards=[shaped_reward(c,m,direct,asked,y) for c,m in zip(correct,moves,strict=True)]
    rs=torch.tensor(rewards,dtype=torch.float64)
    advantages=((rs-rs.mean())/(rs.std(unbiased=False)+1e-6)).tolist()
    return dict(id=x["id"],moves=moves,picks=picks,correct=correct,rewards=rewards,advantages=advantages,
                old=old,init=defaults,y=y,available=bool(x["observation"]))


def state_loss(lp, actions, old, advantages, choice):
    old=lp.new_tensor(old)
    ratio=(lp[actions]-old).exp()
    adv=lp.new_tensor(advantages)
    task=-torch.minimum(ratio*adv,ratio.clamp(.8,1.2)*adv).mean()
    bias=torch.zeros_like(lp)
    bias[choice]=1/.8
    kl=(lp.exp()*(lp-bias.log_softmax(0))).sum()
    return task,kl,ratio.detach()


def question_loss(model,proc,x,ref,trace,arm):
    parent,direct,asked=trace["init"]
    moves,picks,old,adv=(trace[k] for k in ("moves","picks","old","advantages"))
    y=trace["y"]
    route=policy(model,proc,x,ref,"route",parent)
    rt,rkl,rr=state_loss(route,moves,[z[0] for z in old],adv,parent)
    if arm=="ce":
        rt=-route[int(asked==y)] if (direct==y)!=(asked==y) else route.sum()*0
    at=route.new_zeros(())
    akl=route.new_zeros(())
    ratios=[rr]
    for m in sorted(set(moves)):
        ix=[i for i,a in enumerate(moves) if a==m]
        chosen=asked if m else direct
        lp=policy(model,proc,x,ref,answer_state(x,m),chosen)
        task,kl,ratio=state_loss(lp,[picks[i] for i in ix],[old[i][1] for i in ix],
                                 [adv[i] for i in ix],chosen)
        at=at+len(ix)/8*(task if arm=="grpo" else -lp[y])
        akl=akl+len(ix)/8*kl
        ratios.append(ratio)
    ratios=torch.cat(ratios)
    loss=(rt+at+.02*(rkl+akl))*.5
    return loss,dict(route_task=rt.item(),answer_task=at.item(),kl=(rkl+akl).item()/2,
                     ratio_error=float((ratios-1).abs().max()),clip_fraction=float(((ratios<.8)|(ratios>1.2)).float().mean()))


def train(run,rows,seed,arm,smoke):
    tag=("smoke_" if smoke else "")+str(seed)
    path=run/tag/arm
    path.mkdir(parents=True,exist_ok=True)
    cfg=base.load(run/"protocol.json")
    binding=dict(protocol=base.sha(run/"protocol.json"),engine=base.sha(Path(__file__)),
                 arm=arm,seed=seed,smoke=smoke,rows=len(rows))
    if (path/"done.json").exists():
        done=base.load(path/"done.json")
        assert done["binding"]==binding and done["weight"]==base.sha(path/"adapter/adapter_model.safetensors")
        return
    refs=run/"refs/train"
    assert base.load(refs/"binding.json")==ref_binding(cfg["files"]["train.json"])
    defaults=base.load(run/f"train_{seed}.json")
    gold=base.load(run/"supervision.json")
    torch.manual_seed(seed)
    rng=torch.Generator().manual_seed(20261209 if smoke else seed)
    model,proc=load_model(SFT,True)
    params={k:p for k,p in model.named_parameters() if p.requires_grad}
    assert params and all("lora_" in k and "language_model" in k for k in params)
    initial={k:p.detach().cpu().clone() for k,p in params.items()}
    optimizer=torch.optim.AdamW(params.values(),lr=3e-6,weight_decay=.01)
    ck=path/"resume.pt"
    start=0
    elapsed=0.
    if ck.exists():
        saved=torch.load(ck,map_location="cpu",weights_only=True)
        assert saved["binding"]==binding
        with torch.no_grad():
            for k,p in params.items():
                p.copy_(saved["weights"][k])
        optimizer.load_state_dict(saved["optimizer"])
        rng.set_state(saved["rng"])
        torch.set_rng_state(saved["cpu"])
        torch.cuda.set_rng_state(saved["cuda"])
        start=saved["batch"]
        elapsed=saved["seconds"]
    clock=time.monotonic()
    batches=math.ceil(len(rows)/4)
    for b in range(start,batches):
        group=rows[b*4:b*4+4]
        frozen=[base.load(refs/(x["id"]+".json")) for x in group]
        if arm=="ce":
            rl=base.load(run/tag/"grpo"/"steps"/f"{b:04}.json")
            trace=rl["trace"]
        else:
            trace=[rollout(model,proc,x,f,defaults[x["id"]],gold[x["id"]],rng) for x,f in zip(group,frozen,strict=True)]
        assert all(t["id"]==x["id"] and t["init"]==defaults[x["id"]] and t["y"]==gold[x["id"]] for x,t in zip(group,trace,strict=True))
        updates=[]
        for epoch in range(2):
            s=2*b+epoch+1
            lr=3e-6*min(s/8,(2*batches-s+1)/max(1,2*batches-7))
            optimizer.param_groups[0]["lr"]=lr
            optimizer.zero_grad(set_to_none=True)
            stats=[]
            for x,f,t in zip(group,frozen,trace,strict=True):
                loss,detail=question_loss(model,proc,x,f,t,arm)
                (loss/len(group)).backward()
                stats.append(detail)
            norm=float(torch.nn.utils.clip_grad_norm_(params.values(),1.,error_if_nonfinite=True))
            optimizer.step()
            updates.append(dict(lr=lr,norm=norm,stats=stats))
        put(path/"steps"/f"{b:04}.json",dict(trace=trace,updates=updates))
        state=dict(batch=b+1,weights={k:p.detach().cpu() for k,p in params.items()},
                   optimizer=optimizer.state_dict(),rng=rng.get_state(),cpu=torch.get_rng_state(),
                   cuda=torch.cuda.get_rng_state(),binding=binding,seconds=elapsed+time.monotonic()-clock)
        torch.save(state,path/"resume.tmp")
        os.replace(path/"resume.tmp",ck)
        print(tag,arm,b+1,"/",batches,round(state["seconds"],1),flush=True)
    change=max(float((initial[k]-p.detach().cpu()).abs().max()) for k,p in params.items())
    assert change>0
    model.save_pretrained(path/"adapter")
    put(path/"done.json",dict(binding=binding,weight=base.sha(path/"adapter/adapter_model.safetensors"),max_change=change,
        updates=2*batches,questions=len(rows),seconds=elapsed+time.monotonic()-clock,peak_bytes=torch.cuda.max_memory_allocated()))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run",type=Path)
    ap.add_argument("stage",choices=["refs","grpo","ce"])
    ap.add_argument("seed",type=int,choices=CHAINS)
    ap.add_argument("--smoke",action="store_true")
    a=ap.parse_args()
    cfg=base.load(a.run/"protocol.json")
    assert base.sha(SFT/"adapter_model.safetensors")==WEIGHT==cfg["languagesft"]
    for name in ("train.json","supervision.json",f"train_{a.seed}.json"):
        assert base.sha(a.run/name)==cfg["files"][name]
    rows=chosen_rows(base.load(a.run/"train.json"),a.seed,a.smoke)
    if a.stage=="refs":
        reference(a.run,rows,cfg["files"]["train.json"])
    else:
        train(a.run,rows,a.seed,a.stage,a.smoke)


if __name__=="__main__":
    main()
