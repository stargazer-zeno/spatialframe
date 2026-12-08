"""Independently audit 9B optimizer steps, adapter tensors and P4a memory gate.

Usage: paper_p4_audit.py RUN smoke|SEED. Compares the public input order and
schedule with the frozen 4B counterpart and emits a new, separate audit receipt.
"""
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import torch
from safetensors.torch import load_file
from mirrorframe.io import sha256,write_json
from paper_p4_sft import MODEL
from train_native_sft_v1 import DATA


def headroom_pass(available_bytes):
    return available_bytes>=1.5*1024**3


def audit(run,name):
    read=lambda p:json.loads(p.read_bytes())
    p=read(run/'protocol.json')
    out=run/name
    current=read(out/'protocol.json')
    historical=read(Path(p['upstream'])/name/'protocol.json')
    for key in ('dataset','seed','smoke','epochs','samples','steps','accumulation','learning_rate','warmup',
                'max_pixels','rank','alpha','weight_decay','dropout','order_sha256'):
        assert current[key]==historical[key],key
    ids=[json.loads(l)['id'] for l in (DATA/'train_inputs.jsonl').read_text().splitlines()]
    random.Random(current['seed']).shuffle(ids)
    assert hashlib.sha256('\n'.join(ids[:current['samples']]).encode()).hexdigest()==current['order_sha256']
    assert current['model']==str(MODEL) and current['model_config_sha256']==sha256(MODEL/'config.json')
    entries=[json.loads(l) for l in (out/'steps.jsonl').read_text().splitlines()]
    steps=len(entries);assert steps==current['steps']==(1 if name=='smoke' else 281)
    for step,v in enumerate(entries,1):
        assert v['step']==step and v['samples']==min(step*8,current['samples'])
        assert v['lr']==1e-4*min(step/8,(steps-step+1)/max(1,steps-8))
        assert all(math.isfinite(v[k]) for k in ('loss','grad_norm','parameter_delta','seconds'))
        assert v['parameter_delta']>0
    adapter=out/'adapter'
    sha=sha256(adapter/'adapter_model.safetensors')
    assert sha==read(out/'result.json')['weights_sha256']
    cfg=read(adapter/'adapter_config.json')
    targets=cfg['target_modules']
    assert (cfg['r'],cfg['lora_alpha'],cfg['lora_dropout'],cfg['base_model_name_or_path'])==(8,16,0,str(MODEL))
    weights=load_file(str(adapter/'adapter_model.safetensors'),device='cpu')
    expected={'q_proj','k_proj','v_proj','o_proj','in_proj_qkv'}
    layers=read(MODEL/'config.json')['text_config']['layer_types']
    prefixes={k.removesuffix('.lora_B.weight') for k in weights if k.endswith('.lora_B.weight')}
    assert len(weights)==2*len(prefixes)
    canonical=set()
    for i,kind in enumerate(layers):
        path=f'base_model.model.model.language_model.layers.{i}.'
        projections=['linear_attn.in_proj_qkv'] if kind=='linear_attention' else ['self_attn.'+x for x in sorted(expected-{'in_proj_qkv'})]
        canonical.update(path+op for op in projections)
    assert prefixes==canonical
    assert set(targets) in (expected,{p.removeprefix('base_model.model.') for p in prefixes})
    for prefix in prefixes:
        a,b=[weights[prefix+'.lora_'+n+'.weight'] for n in ('A','B')]
        assert a.shape[0]==b.shape[1]==8 and all(torch.isfinite(v).all() for v in (a,b))
    assert any(torch.count_nonzero(v) for k,v in weights.items() if '.lora_B.' in k)
    resource=read(out/'resource.json')
    result=dict(seed=current['seed'],samples=current['samples'],steps=steps,order=current['order_sha256'],
                adapter_sha256=sha,config_sha256=sha256(adapter/'adapter_config.json'),pairs=len(prefixes),
                steps_sha256=sha256(out/'steps.jsonl'),**resource)
    if name=='smoke':
        reload=read(out/'reload.json')
        assert reload['exact'] and len(reload['rows'])==8 and reload['rows']==read(out/'before_reload.json')
        result.update(passed=headroom_pass(resource['headroom_bytes']),reload_exact=True,loss=entries[0]['loss'],
                      total_training_gpu_hours_est=3*281*resource['train_seconds']/3600)
        write_json(run/'smoke_gate.json',result)
    write_json(run/(name+'_audit.json'),result)


if __name__=='__main__':audit(Path(sys.argv[1]),sys.argv[2])
