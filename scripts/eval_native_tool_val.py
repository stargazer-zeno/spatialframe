"""Evaluate completed English tool observations. Usage: eval_native_tool_val.py RUN infer|score.

Shares the frozen direct SFT baseline and scores two equal crops from each audited
observation. Scores D/F/R/RO on the full validation set, including real fallbacks.
"""
import argparse
from collections import Counter, defaultdict
import json
import math
import os
from pathlib import Path
import subprocess
import time

from PIL import Image
from annotation.native_official import score
from eval_native_sft_v1 import TRAIN, DATA
from mirrorframe.evaluate import bootstrap
from mirrorframe.io import read_jsonl, sha256, write_json, write_jsonl
from mirrorframe.overlay_diagnostic import free_gpus

BASE = Path('reports/native_sft_val_v1')


def read(p):
    return json.loads(Path(p).read_text())


def normalized_entropy(values):
    exp = [math.exp(v-max(values)) for v in values]
    prob = [v/sum(exp) for v in exp]
    return -sum(p*math.log(p) for p in prob if p)/math.log(len(prob))


def bounds(row, obs, run, size):
    w,h=size
    if row['route']=='limb_v3':
        g=obs['tool']['observations']
        boxes=[g['subject_box'],g['target_box']]
    else:
        g=read(run/'items'/row['id']/'normalized_geometry.json')['value']
        boxes=[[x*(w if i%2==0 else h)/1000 for i,x in enumerate(b)]
               for b in [g['owner_box'],g['target_box'],*g['evidence_boxes']] if b is not None]
    x1,y1=min(b[0] for b in boxes),min(b[1] for b in boxes)
    x2,y2=max(b[2] for b in boxes),max(b[3] for b in boxes)
    dx,dy=(x2-x1)*.15,(y2-y1)*.15
    return [max(0,math.floor(x1-dx)),max(0,math.floor(y1-dy)),min(w,math.ceil(x2+dx)),min(h,math.ceil(y2+dy))]


def infer(run, packet, config):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor
    direct_protocol=read(BASE/'protocol.json')
    assert direct_protocol['adapter']['weights_sha256']==sha256(TRAIN/'adapter/adapter_model.safetensors')
    records={r['id']:read(run/'results'/(r['id']+'.json'))['observation'] for r in packet}
    free,_=free_gpus()
    apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid','--format=csv,noheader'],text=True).splitlines()
    gpu=next((u for _,u in free if u not in apps),None)
    if not gpu:raise RuntimeError('No idle GPU')
    os.environ['CUDA_VISIBLE_DEVICES']=gpu
    processor=AutoProcessor.from_pretrained(direct_protocol['base'],local_files_only=True)
    processor.image_processor.max_pixels=direct_protocol['max_pixels']
    processor.image_processor.size['longest_edge']=direct_protocol['max_pixels']
    tokens=[processor.tokenizer.encode(letter,add_special_tokens=False) for letter in 'ABCD']
    assert tokens==direct_protocol['token_ids']
    model=AutoModelForImageTextToText.from_pretrained(direct_protocol['base'],local_files_only=True,
                    dtype=torch.bfloat16,device_map={'':0},attn_implementation='sdpa')
    model=PeftModel.from_pretrained(model,TRAIN/'adapter',is_trainable=False).eval()
    with torch.inference_mode(), (run/'crop_predictions.jsonl').open('x') as stream:
        for row in packet:
            obs=records[row['id']]
            rec=dict(id=row['id'],available=obs['status']=='ok',failure=obs.get('failure'))
            if rec['available']:
                assert sha256(obs['image'])==obs['proposed_image_sha256'] and sha256(row['image'])==row['image_sha256']
                with Image.open(row['image']) as raw, Image.open(obs['image']) as marked:
                    assert raw.size==marked.size
                    crop=bounds(row,obs,run,raw.size)
                    rec.update(crop=crop,marked_sha256=obs['proposed_image_sha256'])
                    for mode,im in [('marked',marked),('plain',raw)]:
                        start=time.monotonic()
                        text='\n'.join([row['question'],*row['options'],'Answer with the option letter only.'])
                        msg=dict(role='user',content=[dict(type='image',image=im.convert('RGB').crop(crop)),
                                                      dict(type='text',text=text)])
                        batch=processor.apply_chat_template([msg],tokenize=True,add_generation_prompt=True,
                                  enable_thinking=False,return_dict=True,return_tensors='pt').to(model.device)
                        out=model(**batch,use_cache=False,logits_to_keep=1).logits[0,-1]
                        values=out[[t[0] for t in tokens[:len(row['options'])]]].float()
                        assert torch.isfinite(values).all()
                        rec[mode]=dict(prediction='ABCD'[int(values.argmax())],logits=values.tolist(),
                                seconds=time.monotonic()-start,tokens=batch.input_ids.numel())
            print(json.dumps(rec),file=stream,flush=True)


def summarize(run, packet, config):
    d=read_jsonl(BASE/'sft.jsonl')
    gold=read_jsonl(DATA/'val_gold.jsonl')
    views=read_jsonl(run/'crop_predictions.jsonl')
    sources={r['id']:r['source_group'] for r in read_jsonl(DATA/'sources.jsonl') if r['split']=='val'}
    assert [r['id'] for r in packet]==[r['id'] for r in d]==[r['id'] for r in views]==[r['id'] for r in gold]
    assert len(set(sources))==556 and sha256(DATA/'val_gold.jsonl')==read(BASE/'protocol.json')['evaluation']['val_gold.jsonl']
    records=[]
    ctrl=[]
    for row,base,view in zip(packet,d,views,strict=True):
        ident=row['id']
        item=dict(id=ident,direct=base['prediction'],entropy=normalized_entropy(base['logits']),
                  available=view['available'],failure=view['failure'])
        for mode in ('marked','plain'):
            item[mode]=view[mode]['prediction'] if item['available'] else item['direct']
        records.append(item)
        if row['category']=='animal':
            response=read(run/'items'/ident/'animal_direct.json')
            value=response.get('value') or {}
            letter=value.get('prediction','') if isinstance(value,dict) else ''
            ctrl.append(dict(id=ident,shift=0,prediction=letter))
    def predictions(th,mode):
        return [dict(id=r['id'],shift=0,prediction=r[mode] if r['entropy']>=th else r['direct']) for r in records]
    candidates=[]
    for th in config['thresholds']:
        metric=score(gold,predictions(th,'marked'))
        candidates.append(dict(threshold=th,requests=sum(r['entropy']>=th for r in records),correct=metric['correct']))
    selected=max(candidates,key=lambda x:(x['correct'],-x['requests'],x['threshold']))
    threshold=selected['threshold']
    modes={'D':d,'F':predictions(0,'marked'),'R':predictions(threshold,'marked'),'RO':predictions(threshold,'plain')}
    scores={k:score(gold,v) for k,v in modes.items()}
    assert scores['D']==read(BASE/'scores.json')['sft']
    comparisons={}
    for a,b in [('R','D'),('R','RO'),('F','D'),('R','F')]:
        clusters=defaultdict(list)
        fixed=broken=0
        for x,y,g in zip(modes[a],modes[b],gold,strict=True):
            delta=int(x['prediction']==g['answer'])-int(y['prediction']==g['answer'])
            clusters[sources[g['id']]].append(delta)
            fixed+=delta==1
            broken+=delta==-1
        comparisons[a+'-'+b]=dict(fixed=fixed,broken=broken,ci95=bootstrap(clusters))
    costs=defaultdict(Counter)
    attempts=list((run/'items').glob('*/*_attempts/*.json'))
    for f in attempts:
        rec=read(f)
        role='animal_direct' if f.parent.name.startswith('animal_direct') else 'physical_localization_and_audit'
        usage=(rec.get('raw') or {}).get('usage') or {}
        costs[role].update(calls=1,seconds=rec.get('seconds',0),tokens=usage.get('total_tokens',0))
    deployment = {}
    for name, threshold_used in [('D',2),('R',threshold),('RO',threshold),('F',0)]:
        cost=Counter()
        for row,raw,view in zip(packet,records,views,strict=True):
            if raw['entropy'] < threshold_used:
                continue
            cost['tool_requests'] += 1
            cost['unavailable'] += int(not view['available'])
            cost['second_sft_forwards'] += int(view['available'])
            item=run/'items'/row['id']
            for stage in ('pixel_geometry','pixel_audit','face_geometry','candidate_select','render_audit'):
                entry=item/(stage+'.json')
                if entry.exists():
                    cost['api_stages'] += 1
                    reply=read(entry)
                    cost['reported_api_tokens'] += ((reply.get('raw') or {}).get('usage') or {}).get('total_tokens',0)
            if row['route']=='limb_v3':
                candidate=read(run/'human_candidates'/(row['id']+'.json'))
                cost['detector_pose_component_calls'] += len(candidate['record']['calls'])
        deployment[name]=dict(cost,original_sft_forwards=556)
    for row,g in zip(records,gold,strict=True):
        row.update(request=row['entropy']>=threshold,family=g['family'],answer=g['answer'])
    availability=Counter(r['failure'] or 'unknown' for r in records if not r['available'])
    animalgold=[g for g in gold if g['family']!='human2']
    write_jsonl(run/'paired.jsonl',records)
    write_json(run/'metrics.json',dict(threshold_candidates=candidates,selected=selected,scores=scores,comparisons=comparisons,
        available=sum(r['available'] for r in records),requested_available=sum(r['request'] and r['available'] for r in records),
        fallback_reasons=availability,deployment=deployment,animal_api_control=score(animalgold,ctrl),costs=costs,
        cached_api_responses=sum('reused' in read(f) for f in (run/'items').glob('*/*json') if f.name in ('pixel_geometry.json','pixel_audit.json')),
        crop_inference_seconds=sum(v[m]['seconds'] for v in views if v['available'] for m in ('marked','plain')),
        crop_prefill_tokens=sum(v[m]['tokens'] for v in views if v['available'] for m in ('marked','plain'))))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('run',type=Path)
    p.add_argument('stage',choices=['infer','score'])
    args=p.parse_args()
    cfg=read(args.run/'protocol.json')
    assert sha256(args.run/'packet.jsonl')==cfg['packet_sha256'] and sha256(BASE/'sft.jsonl')==cfg['direct_sha256']
    (infer if args.stage=='infer' else summarize)(args.run,read_jsonl(args.run/'packet.jsonl'),cfg)
