"""Validate the specialist processor on six real input packs, without inference.

Usage: MODEL_DIR AUTHOR_ZIP S3A_RUN PLAN_DIR NEW_JSON. Check each ordered
question and option, view order, padding and per-prompt visual token counts.
Store counts and file hashes only. Does not load labels or run generation.
"""
import json
from pathlib import Path
import sys

import torch
from v4_s3_assets import sha
from v4_s3_population import ASSETS, EXPECTED, checked, write
from v4_s3d_direct import messages, load_jobs, rgb, PLAN
from v4_s3d_direct_score import decode
from v4_s3d_specialist import options,system_message
from v4_s3_replay import inputs


def prepare(sp,archive,scope,folder,out):
    import transformers
    from transformers import AutoProcessor
    system = system_message(archive)
    proc = AutoProcessor.from_pretrained(sp,padding_side='left',use_fast=True,local_files_only=True)
    if proc.tokenizer.padding_side!='left':
        raise ValueError('padding')
    q = inputs(scope,'questions.json')
    results = {}
    def sample(ds):
        jobs = list(load_jobs(scope,folder,ds,False))
        if sum(job['turn']==0 for job,_,_ in jobs)!=EXPECTED[ds]:
            raise ValueError('count')
        for job,_,views in jobs:
            names = options(q[job['uid']],job['perm'])
            for j,label in enumerate(names):
                for d in (label,'ABCD'[j]):
                    if decode('<answer>'+d+'</answer>',names)!=j:
                        raise ValueError('option mismatch')
        job,text,views = max(jobs,key=lambda r:len(r[2]))
        pixels = [rgb(checked(ASSETS/a['image'],a['image_sha256'])) for a in views]
        prompt = proc.apply_chat_template(messages(system,text,len(views)),tokenize=False,add_generation_prompt=True)
        if prompt.count('<|image_pad|>')!=len(views) or text not in prompt:
            raise ValueError('template')
        results[ds] = dict(calls=len(jobs),questions=EXPECTED[ds],sample_views=len(views))
        return prompt,pixels
    for group in (('3DSRBench','COMFORT','BLINK'),('CV-Bench','MirrorQA','HSSD')):
        batch = list(map(sample,group))
        ims = [img for _,views in batch for img in views]
        t = proc(text=[p for p,v in batch],images=ims,padding=True,return_tensors='pt')
        if len(t.image_grid_thw)!=len(ims):
            raise ValueError('images dropped')
        image_id = proc.tokenizer.convert_tokens_to_ids('<|image_pad|>')
        rows = torch.split(t.image_grid_thw,[len(v) for p,v in batch])
        for ds,r,ids in zip(group,rows,t.input_ids,strict=True):
            n = int((ids==image_id).sum())
            if n!=int(r.prod(dim=-1).sum())//(proc.image_processor.merge_size**2):
                raise ValueError('grid mismatch')
            results[ds].update(image_tokens=n,padded_length=len(ids))
    print(write(out,dict(plan=PLAN,script=sha(Path(__file__)),results=results,
                     transformers=transformers.__version__,processor=type(proc.image_processor).__name__,
                     predictions=0,evidence_verified=False)))


if __name__=='__main__':
    prepare(*map(Path,sys.argv[1:]))
