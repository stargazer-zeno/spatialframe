"""Collect two independent P5 machine annotations. Run from the checkout with a fresh or matching run directory.

Reads frozen public photos/questions and historical pilot references. Saves individual API
receipts, pilot diagnostics, consensus labels and a disagreement queue separate from human gold.
"""
import base64
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import re
import sys
import time

from PIL import Image
import requests

from mirrorframe.io import sha256
from mirrorframe.vlm_review_api import load_config
from paper_p5_sources import load, rows, store

MODELS = ('claude-sonnet-4-6', 'kimi-k2.5')
SOURCE = Path('artifacts/runs/p5_collection_20261209T005550Z_pengxingchen-91')
HISTORY = Path('data/annotations/native_final_review_v2')
PAIR = Path('data/annotations/assisted_reviewed_v1/pairs.jsonl')


def pilot(excluded=frozenset()):
    inputs = {r['id']: r for r in rows(HISTORY/'train_inputs.jsonl')}
    samples = []
    for family in ('human2', 'animal4'):
        gold = [r for r in rows(HISTORY/'train_gold.jsonl') if r['family']==family and r['id'] not in excluded]
        for letter in ('AB' if family=='human2' else 'ABCD'):
            selected = sorted((g for g in gold if g['answer']==letter), key=lambda g:g['id'])
            for g in selected[:8//(2 if family=='human2' else 4)]:
                it = inputs[g['id']]
                samples.append(dict(id=g['id'], image=it['image'], frame='body', group=family, question=it['question'],
                                    options=[s[3:] for s in it['options']], reference=letter))
    for answer in ('left','right'):
        chosen = sorted((r for r in rows(PAIR) if r['frame']=='screen' and r['semantic_answer']==answer and r['human_review'] and r['sample_id'] not in excluded),key=lambda r:r['sample_id'])
        for r in chosen[:4]:
            samples.append(dict(id=r['sample_id'],image=str(Path('/root/nas/MirrorReasoning/Dataset/images')/r['image']),
                                frame='screen',group='screen',question=r['question'],options=['Left','Right'],reference='AB'[answer=='right']))
    assert len(samples)==24
    return samples


def explicit_choice(raw, options):
    candidates = set()
    for line in raw.strip().splitlines():
        line = line.strip().replace('**', '').strip()
        match = re.fullmatch(r'([A-D?])(?:[.)](?: +(.+))?)?', line, re.I)
        if match:
            letter = match[1].upper()
            if letter == '?' or letter in 'ABCD'[:len(options)]:
                if not match[2] or (letter != '?' and match[2].strip().rstrip('.').lower() == options[ord(letter)-65].lower()):
                    candidates.add(letter)
    return candidates.pop() if len(candidates) == 1 else None


def annotate(run, stage, model, row, cfg, semantic=False):
    out = run/stage/model/(row['id']+'.json')
    if out.exists():
        return load(out)
    with Image.open(row['image']) as im:
        im=im.convert('RGB')
        im.thumbnail((1024,1024))
        buf=io.BytesIO()
        im.save(buf,format='PNG')
    options=row['options']
    prompt=('Answer from the '+('depicted subject’s own anatomy' if row['frame']=='body' else 'displayed image coordinates')+
            '. Return just the option letter, or ? if the target or side cannot be determined.\n'+row['question']+'\n'+
            '\n'.join(chr(65+i)+'. '+s for i,s in enumerate(options)))
    msg=[{'type':'image_url','image_url':{'url':'data:image/png;base64,'+base64.b64encode(buf.getvalue()).decode()}},
         {'type':'text','text':prompt}]
    attempts=[]
    choice=None
    for retry in range(3):
        try:
            response=requests.post(cfg['VLM_CHAT_COMPLETIONS_URL'],headers={'Authorization':'Bearer '+cfg['VLM_API_KEY']},
                json=dict(model=model,messages=[dict(role='user',content=msg)],max_tokens=2048),timeout=(15,150),allow_redirects=False)
            record=dict(status=response.status_code)
            attempts.append(record)
            if response.ok:
                obj=response.json()
                if model not in (obj.get('model') or '').lower():
                    raise RuntimeError('unexpected returned model: '+str(obj.get('model')))
                raw=obj['choices'][0]['message'].get('content') or ''
                record.update(text=raw,model=obj.get('model'),request_id=obj.get('id'),usage=obj.get('usage'),
                              finish=obj['choices'][0].get('finish_reason'))
                v=raw.strip().upper().strip('.')
                if v in list('ABCD'[:len(options)])+['?']:
                    choice=v
                if semantic:
                    choice=explicit_choice(raw,options)
                break
            if response.status_code in (401,403):
                raise RuntimeError('gateway denied requested model '+model)
        except (requests.Timeout,requests.ConnectionError) as exc:
            attempts.append(dict(status=type(exc).__name__))
        time.sleep(2**retry)
    receipt=dict(id=row['id'],model=model,choice=choice,attempts=attempts,image_sha256=sha256(row['image']))
    store(out,receipt)
    return receipt


def main(run, gemini=False):
    cfg=load_config('/root/nas/spatialframe/.env')
    models=('gemini-3.8-flash','kimi-k2.5') if gemini else MODELS
    excluded={r['id'] for r in pilot()} if gemini else set()
    items=pilot(excluded)
    drafts=SOURCE/'frozen_drafts.json'
    assert sha256(drafts)==load(SOURCE/'draft_seal.json')['sha256']
    conf=dict(models=models,explicit_option_parser=gemini,gemini_control_conflict=gemini,worker=sha256(__file__),drafts=sha256(drafts),pilot=items,
              gate='each model strictly above chance in each 8-item stratum; report common errors',
              label_origin='model_consensus',human_gold=False)
    if not (run/'protocol.json').exists():
        store(run/'protocol.json',conf)
    assert load(run/'protocol.json')==json.loads(json.dumps(conf))
    for stage in ('pilot','production'):
        jobs=[(model,row) for row in items for model in models]
        with ThreadPoolExecutor(max_workers=6) as pool:
            results=list(pool.map(lambda j:annotate(run,stage,*j,cfg,gemini),jobs))
        if stage=='pilot':
            stats={};common=Counter()
            for row,a,b in zip(items,results[::2],results[1::2]):
                for v in (a,b):
                    key=v['model']+'/'+row['group']
                    stats[key]=stats.get(key,0)+int(v['choice']==row['reference'])
                if a['choice']==b['choice'] and a['choice'] in list('ABCD') and a['choice']!=row['reference']:
                    common[row['group']]+=1
            passed=all(n>(2 if k.endswith('/animal4') else 4) for k,n in stats.items())
            summary=dict(correct_out_of_eight=stats,agreed_wrong=dict(common),passed=passed)
            if not (run/'pilot_result.json').exists():store(run/'pilot_result.json',summary)
            print(summary,flush=True)
            if not passed:return
            items=[]
            for r in load(drafts):
                assert sha256(SOURCE/r['image'])==r['sha256']
                for frame in ('body','screen'):
                    uid=hashlib.sha256((r['key']+'|'+frame).encode()).hexdigest()[:24]
                    items.append(dict(id=uid,image=str(SOURCE/r['image']),frame=frame,question=r['draft'][frame+'_question'],
                               options=r['draft']['options'] if frame=='body' else ['Left','Right']))
            assert len(items)==800
        else:
            labels=[];queue=[]
            for row,a,b in zip(items,results[::2],results[1::2]):
                match=a['choice']==b['choice'] and a['choice'] in list('ABCD')
                label=dict(id=row['id'],answer=row['options'][ord(a['choice'])-65] if match else None,
                           status='consensus' if match else 'review')
                labels.append(label)
                if not match:queue.append(dict(id=row['id'],question=row['question'],image=row['image'],options=row['options'],choices=[a['choice'],b['choice']]))
            for name,value in [('labels',labels),('review_queue',queue),('inputs',items)]:
                if not (run/(name+'.json')).exists():store(run/(name+'.json'),value)
            print('consensus',len(labels)-len(queue),'review',len(queue),flush=True)


if __name__=='__main__':
    main(Path(sys.argv[1]), '--gemini' in sys.argv[2:])
