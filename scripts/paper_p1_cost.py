"""Audit P1 dev observation-stage latency and zero-shot visual/text token counts.

Usage: paper_p1_cost.py RUN tokens|latency. Token counts reproduce the exact
processor/chat template on original images. Latency compares available hybrid
stage receipts and directly measured local observations on identical questions.
"""
import json
from pathlib import Path
import sys
import numpy as np
from PIL import Image
from native_chain_scores import rotations,SEEDS
from paper_p1_direct import MODELS,INPUT,PROMPT,save,digest
from paper_p1_evidence import read,joint


def tokens(run):
    from transformers import AutoProcessor
    for size in ('4B','9B'):
        proc=AutoProcessor.from_pretrained(MODELS/('Qwen3.5-'+size),local_files_only=True)
        proc.image_processor.max_pixels=262144
        proc.image_processor.size['longest_edge']=262144
        for split in ('dev','test'):
            out=[]
            for item in read(run/(split+'.json')):
                with Image.open(item['image']) as original: im=original.convert('RGB')
                grid=proc.image_processor(images=im,return_tensors='np')['image_grid_thw'][0]
                visual=int(np.prod(grid)//(proc.image_processor.merge_size**2))
                counts=[]
                for shift,_,opts in rotations(item['options']):
                    msg=[dict(role='user',content=[dict(type='image',image=im),dict(type='text',text='\n'.join([item['question'],*opts,PROMPT]))])]
                    template=proc.apply_chat_template(msg,tokenize=False,add_generation_prompt=True,enable_thinking=False)
                    ids=proc.tokenizer(template,add_special_tokens=False).input_ids
                    assert ids.count(proc.image_token_id)==1
                    total=len(ids)-1+visual
                    if not out and not shift:
                        ref=proc.apply_chat_template(msg,tokenize=True,return_dict=True,return_tensors='pt',add_generation_prompt=True,enable_thinking=False)
                        assert ref['input_ids'].shape[-1]==total
                    counts.append(dict(shift=shift,visual=visual,text=total-visual,total=total))
                out.append(dict(id=item['id'],counts=counts))
            save(run/'cost'/size/(split+'.json'),out)
            print(size,split,len(out),flush=True)


def latency(run):
    pose={x['id']:x for x in read(joint.DEV_PUBLIC/'public_evidence.json')}
    items=read(INPUT/'dev.json'); results={}
    for seed in SEEDS:
        rows=[]
        for item in items:
            key=item['id']
            local=read(run/'pure_local'/str(seed)/'rows'/(key+'.json'))
            root=Path(item['tool_record']).parent.parent
            stages=[]
            if local['requested']:
                if item['route']=='limb_v3':
                    packet=root/'human_candidates'/(key+'.json')
                    if packet.exists(): stages.append(('candidate_generation',read(packet)['record']['seconds']))
                for p in sorted((root/'items'/key).glob('*.json')):
                    rec=read(p)
                    if 'seconds' in rec and 'http_status' in rec: stages.append((p.stem,rec['seconds']))
                paw=pose.get(key,{})
                if paw.get('pose_receipt_sha256'):
                    f=joint.DEV_PUBLIC/'items'/item['image_sha256']/'blind_pose.json'
                    assert digest(f)==paw['pose_receipt_sha256']
                    stages.append(('blind_pose',read(f)['seconds']))
            rows.append(dict(id=key,requested=local['requested'],local=local['observation_seconds'],
                             hybrid=sum(s for _,s in stages) if stages or not local['requested'] else None,stages=stages))
        complete=[r for r in rows if r['hybrid'] is not None]
        def stats(k):
            x=[r[k] for r in complete]
            return dict(mean=float(np.mean(x)),p50=float(np.median(x)),p95=float(np.quantile(x,.95)))
        results[str(seed)]=dict(full_n=len(rows),paired_n=len(complete),local_s=stats('local'),hybrid_s=stats('hybrid'),
                                mean_delta_s=float(np.mean([r['local']-r['hybrid'] for r in complete])),rows=rows)
    save(run/'cost'/'dev_tool_latency.json',results)


if __name__=='__main__':
    run=Path(sys.argv[1])
    {'tokens':tokens,'latency':latency}[sys.argv[2]](run)
