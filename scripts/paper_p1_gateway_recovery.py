"""Recover missing closed-model P1 receipts with the exact frozen GPT-4.1 requests.

Usage: paper_p1_gateway_recovery.py RUN. Save each successful rotation before
requesting another. Retain small redacted HTTP error records separately. An
ordinary transport error stays unresolved until an actual response is returned.
"""
import base64
from concurrent.futures import ThreadPoolExecutor,as_completed
import io
from pathlib import Path
import re
import sys
import time

from PIL import Image
import requests

from paper_p1_external import MODEL,ENV,PROMPT,rotations,digest,save,read
import paper_p1_external


def public_error(response):
    try:
        error=response.json().get('error',{})
        if not isinstance(error,dict):error={}
    except ValueError:error={}
    # Keep model/service reason, exclude request bodies, credentials and endpoint query strings.
    def clean(s):
        s=re.sub(r'https?://\S+|[A-Za-z0-9+/=_-]{30,}','[redacted]',str(s))
        return s[:600]
    return {k:clean(error.get(k,'')) for k in ('type','code','message')}


def collect(run):
    cfg=dict(line.split('=',1) for line in ENV.read_text().splitlines() if line.startswith('VLM_'))
    cfg={k:v.strip().strip('"\'') for k,v in cfg.items()}
    root=run/MODEL;protocol=read(root/'protocol.json');identity=digest(root/'protocol.json')
    assert protocol['source']==digest(Path(paper_p1_external.__file__)) and protocol['model']==MODEL
    recovery=run/'gateway_recovery';errors=[];tasks=[]
    for split,expected in protocol['inputs'].items():
        file=run/(split+'.json');assert digest(file)==expected
        for row in read(file):
            if not (root/split/(row['id']+'.json')).exists():tasks.append((split,row))
    def work(task):
        split,row=task
        key=row['id']; dest=root/split/(key+'.json');trace=recovery/split/key
        assert not dest.exists() and digest(Path(row['image']))==row['image_sha256']
        with Image.open(row['image']) as im:
            buf=io.BytesIO();im.convert('RGB').save(buf,format='PNG')
        url='data:image/png;base64,'+base64.b64encode(buf.getvalue()).decode();results=[]
        for shift,order,opts in rotations(row['options']):
            receipt=trace/(str(shift)+'.json')
            if not receipt.exists():
                txt='\n'.join([row['question'],*opts,PROMPT])
                content=[dict(type='image_url',image_url=dict(url=url)),dict(type='text',text=txt)]
                data=dict(model=MODEL,messages=[dict(role='user',content=content)],temperature=0,max_tokens=256)
                start=time.monotonic()
                try:
                    response=requests.post(cfg['VLM_CHAT_COMPLETIONS_URL'],headers={'Authorization':'Bearer '+cfg['VLM_API_KEY']},
                                            json=data,timeout=(15,120))
                except requests.RequestException as exc:
                    failure=dict(status=None,error_type=type(exc).__name__)
                else:
                    if response.ok:
                        v=response.json();answer=v['choices'][0];assert MODEL in v['model']
                        raw=answer['message'].get('content') or ''
                        m=re.fullmatch(r'\s*([A-D])[.。]?\s*',raw,re.I)
                        slot=ord(m[1].upper())-65 if m else -1
                        result=dict(shift=shift,order=order,slot=slot if 0<=slot<len(opts) else -1,
                                    text=raw,model=v['model'],usage=v['usage'],finish=answer['finish_reason'],
                                    refusal=answer['message'].get('refusal'),request_id=v.get('id'))
                        save(receipt,dict(protocol=identity,seconds=time.monotonic()-start,result=result))
                    else:failure=dict(status=response.status_code,error=public_error(response))
                if not receipt.exists():
                    save(trace/('error_'+str(shift)+'_'+str(time.time_ns())+'.json'),failure)
                    continue
            v=read(receipt)
            assert v['protocol']==identity and v['result']['order']==order and v['result']['shift']==shift
            results.append(v)
        if len(results)!=len(row['options']):return key
        save(dest,dict(binding=dict(id=key,split=split,backend=MODEL,protocol=identity),
                       results=[v['result'] for v in results],seconds=sum(v['seconds'] for v in results)))
        return None
    with ThreadPoolExecutor(max_workers=6) as pool:
        for i,f in enumerate(as_completed([pool.submit(work,t) for t in tasks]),1):
            key=f.result()
            if key:errors.append(key)
            if i%50==0:print('attempted',i,'of',len(tasks),'unresolved',len(errors),flush=True)
    summary=dict(attempted=len(tasks),unresolved=sorted(errors),worker=digest(Path(__file__)),protocol=identity)
    save(recovery/('attempt_'+str(time.time_ns())+'.json'),summary)
    if errors: raise RuntimeError(f'{len(errors)} items still lack complete real responses')
    files={str(p.relative_to(run)):digest(p) for p in sorted(root.glob('*/*.json'))}
    assert len(files)==1663
    save(root/'seal.json',dict(files=files))


if __name__=='__main__':collect(Path(sys.argv[1]))
