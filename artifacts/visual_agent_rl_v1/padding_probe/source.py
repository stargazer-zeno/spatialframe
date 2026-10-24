#!/usr/bin/env python3
"""Finite train-only fixed-width BF16 probability/gradient compatibility probe.

Usage: python scripts/probe_pipeline_padding.py INTERFACE_RAW OUTPUT_DIR.
Compare exact padded prefixes with one padded whole-completion forward and a
scalar-position output head. Compare gradients and CPU optimizer copies without
updating model weights. This is a numeric check, not new evaluation data.
"""
import sys,os,time,json,math,shutil
from pathlib import Path
from mirrorframe.io import read_jsonl,write_json,sha256
from mirrorframe.pipeline_resources import read_protocol
from mirrorframe.pipeline_training import load_trainable
from mirrorframe.pipeline_v1 import Policy,available_gpu
from mirrorframe.visual_training import claim_gpu

out=Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=False)
write_json(out/'identity.json',dict(host=os.uname().nodename,pid=os.getpid(),command=sys.argv,
    started_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),source_sha256=sha256(__file__)))
shutil.copyfile(__file__,out/'source.py')
limits=dict(probability_max_abs=1e-5,gradient_relative_l2=.01,gradient_cosine=.9999,
    significant_tensor_relative_l2=.03,significant_tensor_norm_fraction=1e-4,
    update_relative_l2=.01,update_cosine=.9999)
write_json(out/'input.json',dict(raw=str(Path(sys.argv[1]).resolve()),raw_sha256=sha256(sys.argv[1]),
    thresholds=limits,gradient_cases='first decision and first tool_answer',
    objective='GRPO advantage=-.75, old=detached current, reference=old+.01; token mean',
    optimizer='independent CPU copies: AdamW lr1e-6 betas(.9,.999),eps1e-8,weight_decay.01,clip1'))
write_json(out/'gpu.json',claim_gpu(available_gpu()))
import torch
p=read_protocol();model,processor,named=load_trainable(p,True);model.eval();policy=Policy(model,processor,True)
head=model.get_base_model().lm_head
original=head.forward
# Shape-independent scalar-position BF16 GEMM, identical to sampling's one logit.
def scalar_head(hidden):
    return torch.cat([original(hidden[:,i:i+1,:]) for i in range(hidden.shape[1])],1)
head.forward=scalar_head

def padded(prefix,ids,width):
    batch={k:v.clone() for k,v in prefix.items()}
    n=batch['input_ids'].shape[1]
    previous=torch.tensor([ids],dtype=torch.long)
    batch['input_ids']=torch.cat([batch['input_ids'],previous],1)
    length=batch['input_ids'].shape[1]
    batch['input_ids']=torch.nn.functional.pad(batch['input_ids'],(0,width-length),value=248044)
    batch['attention_mask']=torch.cat([torch.ones((1,length),dtype=torch.long),torch.zeros((1,width-length),dtype=torch.long)],1)
    for k in ('token_type_ids','mm_token_type_ids'):
        if k in batch:batch[k]=torch.nn.functional.pad(batch[k],(0,width-n),value=0)
    return {k:v.to(model.device) for k,v in batch.items()}

selected=[]
for row in read_jsonl(sys.argv[1]):
    if row['mode']=='DYNAMIC':
        used=0
        for turn in row['turns']:
            selected.append((turn,32 if turn['kind']=='decision' else 256-used))
            used+=turn['raw']['generated_tokens']
selected=selected[:6];results=[]
for turn,budget in selected:
    prefix=policy.batch(turn['history']);ids=turn['raw']['completion_ids'];n=prefix['input_ids'].shape[1]
    width=math.ceil((n+budget+1)/128)*128
    positions=torch.arange(n-1,n+len(ids)-1,device=model.device)
    with torch.no_grad():
        logits=model(**padded(prefix,ids,width),use_cache=False,logits_to_keep=positions).logits[0].float()/.8
        whole=torch.log_softmax(logits,-1).gather(-1,torch.tensor(ids,device=model.device).reshape(-1,1)).flatten()
        sequential=[]
        for i,token in enumerate(ids):
            position=torch.tensor([n+i-1],device=model.device)
            logits=model(**padded(prefix,ids[:i],width),use_cache=False,logits_to_keep=position).logits[0,0].float()/.8
            sequential.append(torch.log_softmax(logits,-1)[token])
    error=float((whole-torch.stack(sequential)).abs().max())
    # Future-token perturbation must not influence any preceding prediction.
    cut=min(3,len(ids)-1);changed=ids[:cut]+[1246]*(len(ids)-cut)
    with torch.no_grad():
        changed_logits=model(**padded(prefix,changed,width),use_cache=False,logits_to_keep=positions[:cut+1]).logits[0].float()/.8
        changed_lp=torch.log_softmax(changed_logits,-1).gather(-1,torch.tensor(ids[:cut+1],device=model.device).reshape(-1,1)).flatten()
    causal_error=float((changed_lp-whole[:cut+1]).abs().max())
    result=dict(causal_error=causal_error,kind=turn['kind'],generation_budget=budget,prefix=n,tokens=len(ids),width=width,max_abs_error=error,
        whole=whole.tolist(),prefix_probabilities=torch.stack(sequential).tolist())
    results.append(result);write_json(out/'probe.json',dict(results=results,complete=False));print(json.dumps(result),flush=True)
aligned=all(r['max_abs_error']<=1e-5 and r['causal_error']<=1e-5 for r in results)
gradient_results=[]
if aligned:
    from mirrorframe.pipeline_training import objective
    cases=[next(t for t in selected if t[0]['kind']==kind) for kind in ('decision','tool_answer')]
    def comparison(a,b):
        aa=torch.cat([x.flatten().double() for x in a]);bb=torch.cat([x.flatten().double() for x in b])
        return dict(relative_l2=float((aa-bb).norm()/aa.norm()),
            cosine=float(torch.dot(aa,bb)/(aa.norm()*bb.norm())),
            norm_a=float(aa.norm()),norm_b=float(bb.norm()),max_abs=float((aa-bb).abs().max()),
            finite=bool(torch.isfinite(aa).all() and torch.isfinite(bb).all()))
    initial=[v.detach().float().cpu().clone() for v in named.values()]
    def cpu_update(grads):
        values=[torch.nn.Parameter(x.clone()) for x in initial]
        optimizer=torch.optim.AdamW(values,lr=1e-6,betas=(.9,.999),eps=1e-8,weight_decay=.01)
        for value,grad in zip(values,grads):value.grad=grad.clone()
        torch.nn.utils.clip_grad_norm_(values,1.,error_if_nonfinite=True)
        optimizer.step()
        return [value.detach()-base for value,base in zip(values,initial)]
    for turn,budget in cases:
        prefix=policy.batch(turn['history']);ids=turn['raw']['completion_ids'];n=prefix['input_ids'].shape[1]
        width=math.ceil((n+budget+1)/128)*128
        positions=torch.arange(n-1,n+len(ids)-1,device=model.device)
        model.eval()
        with torch.no_grad():
            logits=model(**padded(prefix,ids,width),use_cache=False,logits_to_keep=positions).logits[0].float()/.8
            old=torch.log_softmax(logits,-1).gather(-1,torch.tensor(ids,device=model.device).reshape(-1,1)).flatten()
        model.train();model.config.use_cache=False;grads=[];times=[];losses=[];drifts=[]
        for sequential in (False,True):
            model.zero_grad(set_to_none=True);tick=time.perf_counter();total_loss=0.;drift=0.
            chunks=range(len(ids)) if sequential else [None]
            for i in chunks:
                keep=positions if i is None else positions[i:i+1]
                preceding=ids if i is None else ids[:i]
                targets=ids if i is None else ids[i:i+1]
                logits=model(**padded(prefix,preceding,width),use_cache=False,logits_to_keep=keep).logits[0].float()/.8
                current=torch.log_softmax(logits,-1).gather(-1,torch.tensor(targets,device=model.device).reshape(-1,1)).flatten()
                baseline=old if i is None else old[i:i+1]
                drift=max(drift,float((current.detach()-baseline).abs().max()))
                loss,_,_=objective(current,baseline,baseline+.01,-.75)
                (loss.sum()/len(ids)).backward();total_loss+=float(loss.detach().sum())/len(ids)
            torch.cuda.synchronize();times.append(time.perf_counter()-tick);losses.append(total_loss);drifts.append(drift)
            grads.append([v.grad.detach().float().cpu().clone() for v in named.values()])
        overall=comparison(*grads);updates=comparison(*[cpu_update(g) for g in grads])
        significant=[];zero=[]
        for name,a,b in zip(named,grads[0],grads[1]):
            norm=float(a.norm())
            if norm>=limits['significant_tensor_norm_fraction']*overall['norm_a']:
                significant.append(dict(name=name,relative_l2=float((a-b).norm()/a.norm())))
            if not norm:zero.append(dict(name=name,other_norm=float(b.norm())))
        passed=(max(drifts)<=limits['probability_max_abs'] and overall['finite'] and updates['finite']
            and overall['relative_l2']<=limits['gradient_relative_l2'] and overall['cosine']>=limits['gradient_cosine']
            and all(x['relative_l2']<=limits['significant_tensor_relative_l2'] for x in significant)
            and updates['relative_l2']<=limits['update_relative_l2'] and updates['cosine']>=limits['update_cosine'])
        result=dict(kind=turn['kind'],width=width,gradient=overall,update=updates,significant_tensors=significant,
            zero_gradient_tensors=zero,seconds_whole_prefix=times,losses=losses,train_eval_probability_drifts=drifts,passed=passed)
        gradient_results.append(result);write_json(out/'gradient_probe.json',dict(results=gradient_results,complete=False))
        print(json.dumps({k:v for k,v in result.items() if k not in ('significant_tensors','zero_gradient_tensors')}),flush=True)
    write_json(out/'gradient_probe.json',dict(results=gradient_results,complete=True,all_passed=all(r['passed'] for r in gradient_results)))
write_json(out/'probe.json',dict(results=results,complete=True,all_aligned=aligned,
    gradient_passed=bool(gradient_results) and all(r['passed'] for r in gradient_results)))
