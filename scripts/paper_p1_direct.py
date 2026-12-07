"""Collect blinded real cyclic forwards for P1. Run with RUN and freeze/api/4B/9B.

Per-item atomic receipts bind protocol, public input, rotation and backend. A retry
continues only the same frozen worker, model, and inputs. Grading runs separately.
"""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
import time

from PIL import Image
from native_chain_scores import rotations
from native_answer_rl import forward
from mirrorframe.overlay_diagnostic import free_gpus

HIST = Path('/root/nas/spatialframe_tasks/native-joint-evidence-v1/artifacts/runs')
INPUT = HIST / 'interactive_grpo_20261205T091135Z_pengxingchen-91'
MODELS = Path('/root/nas/model')
ENV = Path('/root/nas/spatialframe/.env')
PROMPT = 'Answer with the option letter only.'


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def save(p, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False) + '\n')
    tmp.replace(p)


def freeze(run):
    run.mkdir(parents=True, exist_ok=False)
    files = {}
    for split in ('dev', 'test'):
        data = json.loads((INPUT / (split+'.json')).read_text())
        rows = [{k: r[k] for k in ('id','image','image_sha256','question','options')} for r in data]
        assert len(rows) == len({r['id'] for r in rows}) == {'dev':556,'test':1107}[split]
        path = run / (split+'.json')
        save(path, rows)
        files[split] = digest(path)
    model = {size:digest(MODELS/('Qwen3.5-'+size)/'.spatialframe-download.json') for size in ('4B','9B')}
    save(run/'protocol.json', dict(files=files, models=model, api='gemini-3.8-flash',
         api_image='RGB PNG at original dimensions', api_temperature=0, api_prompt=PROMPT,
         cyclic='one actual forward per cyclic shift; all correct for Circular',
         api_denominator='all items, invalid outputs scored wrong; transport failures retried',
         local='frozen bfloat16 SDPA, max_pixels 262144, next-letter logits; no adapter',
         grading='seal receipts before opening answer files; paired source bootstrap 2000 seed 20260920'))
    save(run/'source_freeze.json',dict(worker=digest(Path(__file__)),source=subprocess.check_output(
        ['git','rev-parse','HEAD'],text=True).strip(),protocol=digest(run/'protocol.json')))


def api_backend(cfg):
    import requests
    vals = dict(line.split('=',1) for line in ENV.read_text().splitlines() if line.startswith('VLM_'))
    vals = {k:v.strip().strip('"\'') for k,v in vals.items()}
    assert vals['VLM_MODEL'] == cfg['api']
    def predict(item):
        with Image.open(item['image']) as im:
            buf = io.BytesIO()
            im.convert('RGB').save(buf,format='PNG')
        url = 'data:image/png;base64,' + base64.b64encode(buf.getvalue()).decode()
        results = []
        for shift, order, opts in rotations(item['options']):
            msg = [{'type':'image_url','image_url':{'url':url}}, {'type':'text','text':'\n'.join([item['question'],*opts,PROMPT])}]
            for attempt in range(5):
                try:
                    reply = requests.post(vals['VLM_CHAT_COMPLETIONS_URL'],headers={'Authorization':'Bearer '+vals['VLM_API_KEY']},
                        json=dict(model=cfg['api'],messages=[dict(role='user',content=msg)],temperature=0,max_tokens=256),
                        timeout=(15,120))
                    reply.raise_for_status()
                    obj = reply.json()
                    choice = obj['choices'][0]
                    break
                except (requests.RequestException,ValueError,KeyError,IndexError):
                    if attempt == 4: raise RuntimeError('API transport failed for '+item['id'])
                    time.sleep(2**attempt)
            content = choice['message'].get('content') or ''
            match = re.fullmatch(r'\s*([A-D])[.。]?\s*',content,re.I)
            slot = ord(match[1].upper())-65 if match else -1
            results.append(dict(shift=shift,order=order,slot=slot if 0<=slot<len(opts) else -1,
                                text=content,finish=choice.get('finish_reason'),model=obj.get('model'),
                                usage=obj.get('usage'),request_id=obj.get('id')))
        return results
    return predict


def local_backend(size,cfg):
    idle,_ = free_gpus()
    busy = set(subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid','--format=csv,noheader'],text=True).splitlines())
    gpu = next((uid for _,uid in idle if uid not in busy), None)
    if not gpu: raise RuntimeError('No idle GPU')
    os.environ['CUDA_VISIBLE_DEVICES'] = gpu
    import torch
    from transformers import AutoModelForImageTextToText,AutoProcessor
    path = MODELS/('Qwen3.5-'+size)
    assert digest(path/'.spatialframe-download.json') == cfg['models'][size]
    proc=AutoProcessor.from_pretrained(path,local_files_only=True)
    proc.image_processor.max_pixels=262144
    proc.image_processor.size['longest_edge']=262144
    model=AutoModelForImageTextToText.from_pretrained(path,dtype=torch.bfloat16,device_map={'':0},attn_implementation='sdpa',local_files_only=True).eval()
    def predict(item):
        results=[]
        with torch.inference_mode():
            for shift,order,opts in rotations(item['options']):
                scores=forward(model,proc,dict(image=item['image'],question=item['question'],options=opts))
                results.append(dict(shift=shift,order=order,slot=int(scores.argmax()),scores=scores.tolist()))
        return results
    return predict


def collect(run, backend):
    protocol=run/'protocol.json'
    cfg=json.loads(protocol.read_text())
    freeze_record=json.loads((run/'source_freeze.json').read_text())
    assert digest(Path(__file__))==freeze_record['worker'] and digest(protocol)==freeze_record['protocol']
    predict = api_backend(cfg) if backend=='api' else local_backend(backend,cfg)
    for split in ('dev','test'):
        path=run/(split+'.json')
        assert digest(path)==cfg['files'][split]
        rows=json.loads(path.read_text())
        def work(row):
            p=run/backend/split/(row['id']+'.json')
            binding=dict(id=row['id'],protocol=freeze_record['protocol'],backend=backend,split=split)
            if p.exists():
                obj=json.loads(p.read_text())
                assert obj['binding']==binding and len(obj['results'])==len(row['options'])
                return
            assert digest(Path(row['image']))==row['image_sha256']
            start=time.monotonic()
            results=predict(row)
            save(p,dict(binding=binding,results=results,seconds=time.monotonic()-start))
        with ThreadPoolExecutor(max_workers=6 if backend=='api' else 1) as pool:
            for i,_ in enumerate(pool.map(work,rows),1):
                if i%50==0: print(backend,split,i,flush=True)
    files={str(p.relative_to(run)):digest(p) for p in sorted((run/backend).glob('*/*.json'))}
    assert len(files)==1663
    save(run/backend/'seal.json',dict(files=files))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('run',type=Path)
    parser.add_argument('action',choices=['freeze','api','4B','9B'])
    args=parser.parse_args()
    if args.action=='freeze': freeze(args.run)
    else: collect(args.run,args.action)
