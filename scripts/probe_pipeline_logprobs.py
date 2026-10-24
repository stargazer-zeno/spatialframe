#!/usr/bin/env python3
"""Finite train-only numeric compatibility probe; never updates model weights.

Usage: python scripts/probe_pipeline_logprobs.py SAMPLED_JSONL OUTPUT_DIR.
Compare saved sampling scores, whole-completion and exact-prefix logprobs.
"""
import sys,time,json,os
from pathlib import Path
from mirrorframe.pipeline_resources import read_protocol
from mirrorframe.pipeline_training import load_trainable
from mirrorframe.pipeline_v1 import available_gpu,Policy
from mirrorframe.visual_training import claim_gpu
from mirrorframe.io import write_json,read_jsonl,sha256

out=Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=False)
write_json(out/'identity.json',dict(host=os.uname().nodename,pid=os.getpid(),command=sys.argv,started_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),source_sha256=sha256(__file__)))
write_json(out/'gpu.json',claim_gpu(available_gpu()))
p=read_protocol();model,processor,_=load_trainable(p,True);model.eval()
import torch
policy=Policy(model,processor,True);records=[]
fp32='--fp32-head' in sys.argv
if fp32:
    head=model.get_base_model().lm_head
    # Untie the frozen output projection so input embeddings remain BF16.
    head.weight=torch.nn.Parameter(head.weight.detach().float(),requires_grad=False)
    head.register_forward_pre_hook(lambda module,args: (args[0].float(),))
for turn in read_jsonl(sys.argv[1])[0]['turns']:
    if fp32:turn['raw']=policy.generate(turn['history'],32)
    raw=turn['raw'];batch=policy.batch(turn['history'])
    full={k:v.clone() for k,v in batch.items()}
    complete=torch.tensor([raw['completion_ids']],dtype=torch.long)
    full['input_ids']=torch.cat([full['input_ids'],complete],1)
    full['attention_mask']=torch.ones_like(full['input_ids'])
    for key in ('token_type_ids','mm_token_type_ids'):
        if key in full:full[key]=torch.cat([full[key],torch.zeros_like(complete)],1)
    full={k:v.to(model.device) for k,v in full.items()}
    with torch.no_grad():
        logits=model(**full,use_cache=False,logits_to_keep=complete.shape[1]+1).logits[0,:-1].float()/.8
        whole=torch.log_softmax(logits,-1).gather(-1,complete.to(model.device).reshape(-1,1)).flatten().tolist()
    exact=[]
    for i,token in enumerate(raw['completion_ids']):
        b={k:v.clone() for k,v in batch.items()}
        previous=torch.tensor([raw['completion_ids'][:i]],dtype=torch.long)
        b['input_ids']=torch.cat([b['input_ids'],previous],1)
        b['attention_mask']=torch.ones_like(b['input_ids'])
        for k in ('token_type_ids','mm_token_type_ids'):
            if k in b:b[k]=torch.cat([b[k],torch.zeros_like(previous)],1)
        b={k:v.to(model.device) for k,v in b.items()}
        with torch.no_grad():logits=model(**b,use_cache=False,logits_to_keep=1).logits[0,-1].float()/.8
        exact.append(float(torch.log_softmax(logits,-1)[token]))
    rows=[dict(token=processor.tokenizer.decode([t]),id=t,sampled=a,whole=b,exact=c) for t,a,b,c in zip(raw['completion_ids'],raw['sampling_logprobs'],whole,exact)]
    records.append(dict(rows=rows,max_sample_exact=max(abs(r['sampled']-r['exact']) for r in rows),max_sample_whole=max(abs(r['sampled']-r['whole']) for r in rows)))
write_json(out/'probe.json',dict(source=sys.argv[1],source_sha256=sha256(sys.argv[1]),records=records))
print(json.dumps(records,ensure_ascii=False),flush=True)
