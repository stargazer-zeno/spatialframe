"""Native answer RL and matched SFT. Invoke with RUN and a stage; read pinned releases and write only new run assets."""
import argparse
import json
import math
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

from PIL import Image
from mirrorframe.io import read_jsonl, sha256, write_json, write_jsonl
from mirrorframe.overlay_diagnostic import free_gpus
from train_native_sft_v1 import frozen_rows
from eval_native_sft_v1 import TRAIN, DATA
from eval_native_tool_val import bounds, normalized_entropy, read
from annotation.native_official import score

TOOL = Path('reports/native_tool_val_v1')
BASE = Path('reports/native_sft_val_v1')
INIT = TRAIN/'adapter'
SEEDS = (20261120, 20261121, 20261122)


def model_and_processor(adapter, train=False):
    free,_=free_gpus()
    busy=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid','--format=csv,noheader'],text=True).splitlines()
    gpu=next((uid for _,uid in free if uid not in busy),None)
    if not gpu: raise RuntimeError('No idle GPU')
    os.environ['CUDA_VISIBLE_DEVICES']=gpu
    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor
    cfg=read(BASE/'protocol.json')
    assert sha256(INIT/'adapter_model.safetensors')==cfg['adapter']['weights_sha256']
    proc=AutoProcessor.from_pretrained(cfg['base'],local_files_only=True)
    proc.image_processor.max_pixels=cfg['max_pixels']
    proc.image_processor.size['longest_edge']=cfg['max_pixels']
    assert [proc.tokenizer.encode(c,add_special_tokens=False) for c in 'ABCD']==cfg['token_ids']
    m=AutoModelForImageTextToText.from_pretrained(cfg['base'],local_files_only=True,dtype=torch.bfloat16,device_map={'':0},attn_implementation='sdpa')
    m=PeftModel.from_pretrained(m,adapter,is_trainable=train)
    if train:
        m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
        m.enable_input_require_grads()
        m.train()
    else:m.eval()
    return m,proc


def forward(m,proc,row):
    import torch
    with Image.open(row['image']) as im:
        image=im.convert('RGB')
        if row.get('crop'):image=image.crop(row['crop'])
    text='\n'.join([row['question'],*row['options'],'Answer with the option letter only.'])
    msg=dict(role='user',content=[dict(type='image',image=image),dict(type='text',text=text)])
    batch=proc.apply_chat_template([msg],tokenize=True,add_generation_prompt=True,enable_thinking=False,return_dict=True,return_tensors='pt').to(m.device)
    n=len(row['options'])
    raw=m(**batch,use_cache=False,logits_to_keep=1).logits[0,-1,32:32+n].float()
    if not torch.isfinite(raw).all(): raise ValueError('Nonfinite letter logits')
    return raw


def native_tool():
    sys.path.insert(0,str(Path(__file__).resolve().parent/'annotation'))
    import native_tool_val
    return native_tool_val


def routes(run):
    import torch
    t=native_tool()
    assert read(TOOL/'metrics.json')['selected']['threshold']==.75
    rows=frozen_rows()
    val=[r for r in read_jsonl(DATA/'sources.jsonl') if r['split']=='val']
    for k in ('id','image_sha256','source_group'):
        assert not {s[k] for _,_,s in rows}.intersection(r[k] for r in val)
    cfg=t.core.load_config(t.core.ENV)
    hist=read(TOOL/'protocol.json')
    assert (cfg['VLM_MODEL'],cfg['VLM_BASE_URL'])==(hist['model'],hist['base_url'])
    run.mkdir(parents=True,exist_ok=False)
    write_json(run/'protocol.json',dict(model=hist['model'],base_url=hist['base_url'],threshold=.75,
        seeds=SEEDS,lr=1e-5,beta=.02,epochs=1,group_questions=4,actions=8,temperature=.8,
        warmup=8,updates=562,train_questions=2247,val_questions=556,adapter_sha256=sha256(INIT/'adapter_model.safetensors'),
        eval_protocol_sha256=sha256(TOOL/'protocol.json'),runner_sha256=sha256(Path(__file__))))
    m,proc=model_and_processor(INIT)
    with torch.inference_mode(),(run/'routes.jsonl').open('x') as out:
        for row,g,s in rows:
            assert sha256(row['image'])==s['image_sha256']
            v=forward(m,proc,row).tolist()
            category='human' if g['family']=='human2' else 'animal'
            match=re.search(r'\b(hand|foot|arm|leg|knee|wrist|shoulder|elbow|ankle|eye|ear)\b',row['question'],re.I)
            part=match[1].lower() if match else None
            route='animal' if category=='animal' else 'face_pixel_api' if part in ('eye','ear') else 'limb_v3' if part in t.QUERIES else 'unsupported'
            h=normalized_entropy(v)
            print(json.dumps(dict(row,category=category,image_sha256=s['image_sha256'],part=part,route=route,
                  logits=v,entropy=h,requested=h>=.75)),file=out,flush=True)
    records=read_jsonl(run/'routes.jsonl')
    write_jsonl(run/'packet.jsonl',[r for r in records if r['requested']])


def tools_stage(run,stage):
    t=native_tool()
    rows=read_jsonl(run/'packet.jsonl')
    if stage=='candidates':
        t.candidates(run,rows)
        return
    cfg=t.core.load_config(t.core.ENV)
    hist=read(run/'protocol.json')
    assert (cfg['VLM_MODEL'],cfg['VLM_BASE_URL'])==(hist['model'],hist['base_url'])
    api=t.CachedTransport(cfg,run)
    def work(row):
        if api.stop.is_set():return
        dest=run/'results'/(row['id']+'.json')
        if dest.exists():return
        route=row['route']
        if route=='animal':rec=t.repair.tool(api,row)
        elif route=='face_pixel_api':rec=t.human.process(api,row,run,{})
        elif route=='limb_v3':
            cp=run/'human_candidates'/(row['id']+'.json')
            if not read(cp)['record']['candidates']:rec=dict(status='unavailable',failure='no_detector_candidates')
            else:
                rec=t.human.process(api,row,run,{str(cp):sha256(cp)})
                if rec.get('view',{}).get('fallback'):rec.update(status='unavailable',failure='render_fallback')
        else:rec=dict(status='unavailable',failure='unsupported_referent')
        t.core.atom(dest,dict(id=row['id'],observation=rec))
    with ThreadPoolExecutor(max_workers=4) as pool:list(pool.map(work,rows))
    if any(not (run/'results'/(r['id']+'.json')).exists() for r in rows): raise ValueError('Missing tool results')
