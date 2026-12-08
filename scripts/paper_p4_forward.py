"""Compute original, marked and unmarked-crop 9B cyclic scores. Usage: RUN SEED SPLIT.

Reads only frozen public inputs and a fully audited SFT. Uses the historical
single-order forward and records CUDA event time, visual tokens and memory.
Failed splits remain intact; each fresh attempt uses its own directory.
"""
from datetime import datetime,timezone
import json
from pathlib import Path
import sys
import time
from PIL import Image
from native_answer_rl import forward
from native_chain_scores import SEEDS,rotations,validated_pixels
from paper_p1_direct import INPUT,digest,save
from paper_p1_evidence import joint,read
from paper_p4_sft import idle,MODEL


def public(split):
    assert split in ('train','dev','test')
    path=INPUT/(split+'.json')
    expected=read(Path('reports/paper_p0_readiness/P0_readiness.json'))['splits'][split]
    assert digest(path)==expected['sha256']
    items=read(path)
    if split=='train':assert items==joint.public_rows(joint.OLD,'train')
    assert len(items)==expected['frozen_count']
    return items


def collect(run,seed,split):
    import torch
    from transformers import AutoModelForImageTextToText,AutoProcessor
    from peft import PeftModel
    assert all((run/(str(s)+'_audit.json')).is_file() for s in SEEDS)
    if split!='train':assert (run/'train_policies_seal.json').is_file()
    audit=read(run/f'{seed}_audit.json')
    adapter=run/str(seed)/'adapter'
    assert digest(adapter/'adapter_model.safetensors')==audit['adapter_sha256']
    assert digest(adapter/'adapter_config.json')==audit['config_sha256']
    items=public(split)
    root=run/'scores'/str(seed)/split
    assert not (root/'seal.json').exists()
    folder=root/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    folder.mkdir(parents=True)
    gpu,_=idle()
    proc=AutoProcessor.from_pretrained(MODEL,local_files_only=True)
    proc.image_processor.max_pixels=262144
    proc.image_processor.size['longest_edge']=262144
    assert [proc.tokenizer.encode(c,add_special_tokens=False) for c in 'ABCD']==[[32],[33],[34],[35]]
    model=PeftModel.from_pretrained(AutoModelForImageTextToText.from_pretrained(MODEL,local_files_only=True,
        dtype=torch.bfloat16,device_map={'':0},attn_implementation='sdpa'),adapter,is_trainable=False).eval()
    tick=torch.cuda.Event(enable_timing=True)
    tock=torch.cuda.Event(enable_timing=True)
    observed={}
    def before(module,args,kw):
        observed['grid']=kw['image_grid_thw'].detach().cpu().tolist()
        tick.record()
    def after(module,args,out):
        tock.record()
    model.register_forward_pre_hook(before,with_kwargs=True)
    model.register_forward_hook(after)
    totals=dict(physical=0,tokens=0,gpu_ms=0,peak_allocated=0,peak_reserved=0)
    start=time.monotonic()
    with torch.inference_mode(),(folder/'rows.jsonl').open('x') as stream:
        for i,it in enumerate(items):
            validated_pixels(it)
            variants={'raw':(it['image'],None)}
            if it['observation']:
                variants['marked']=(it['observation'],it['crop'])
                if it['crop']:
                    with Image.open(it['image']) as img:full=[0,0,*img.size]
                    if list(it['crop'])!=full:variants['crop']=(it['image'],it['crop'])
            result={};cost={}
            for name,(path,box) in variants.items():
                result[name]=[];cost[name]=[]
                for shift,order,opts in rotations(it['options']):
                    torch.cuda.reset_peak_memory_stats()
                    z=forward(model,proc,dict(image=path,crop=box,question=it['question'],options=opts)).tolist()
                    tock.synchronize()
                    g=observed['grid'];assert len(g)==1
                    visual=g[0][0]*g[0][1]*g[0][2]//proc.image_processor.merge_size**2
                    v=dict(tokens=visual,gpu_ms=tick.elapsed_time(tock),peak_allocated=torch.cuda.max_memory_allocated(),
                           peak_reserved=torch.cuda.max_memory_reserved())
                    result[name].append(z);cost[name].append(v)
                    totals['physical']+=1
                    for k in ('tokens','gpu_ms'):totals[k]+=v[k]
                    for k in ('peak_allocated','peak_reserved'):totals[k]=max(totals[k],v[k])
            stream.write(json.dumps(dict(id=it['id'],scores=result,cost=cost),separators=(',',':'))+'\n')
            if i%100==0:stream.flush();print(seed,split,i,flush=True)
    save(root/'seal.json',dict(seed=seed,split=split,n=len(items),rows=str(folder/'rows.jsonl'),sha256=digest(folder/'rows.jsonl'),
            adapter=audit['adapter_sha256'],worker=digest(Path(__file__)),gpu=gpu,wall_seconds=time.monotonic()-start,**totals))


if __name__=='__main__':collect(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3])
