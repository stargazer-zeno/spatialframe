"""Run the additional gateway-available closed VLM for P1b.

Usage: paper_p1_external.py RUN. Reuse frozen public inputs and all real cyclic
orders; write per-item receipts, actual response model, usage and a blind seal.
"""
import base64
from concurrent.futures import ThreadPoolExecutor
import io
from pathlib import Path
import re
import sys
import time

from PIL import Image
import requests

from native_chain_scores import rotations
from paper_p1_direct import ENV,PROMPT,digest,save
from paper_p1_evidence import read

MODEL='gpt-4.1'


def main(run):
    cfg={k:v.strip().strip('"\'') for k,v in
         (s.split('=',1) for s in ENV.read_text().splitlines() if s.startswith('VLM_'))}
    root=run/MODEL
    protocol=dict(model=MODEL,source=digest(Path(__file__)),inputs=read(run/'protocol.json')['files'],
                  prompt=PROMPT,temperature=0,max_tokens=256,image='RGB PNG original dimensions',
                  shifts='all real cyclic shifts; request once for intentionally shared seed-independent baseline')
    lock=root/'protocol.json'
    if lock.exists():assert read(lock)==protocol
    else:save(lock,protocol)
    identity=digest(lock)
    for split,checksum in protocol['inputs'].items():
        source=run/(split+'.json')
        assert digest(source)==checksum
        def work(row):
            path=root/split/(row['id']+'.json')
            binding=dict(id=row['id'],split=split,backend=MODEL,protocol=identity)
            if path.exists():
                receipt=read(path)
                assert receipt['binding']==binding and len(receipt['results'])==len(row['options'])
                return
            assert digest(Path(row['image']))==row['image_sha256']
            start=time.monotonic()
            with Image.open(row['image']) as im:
                buf=io.BytesIO();im.convert('RGB').save(buf,format='PNG')
            url='data:image/png;base64,'+base64.b64encode(buf.getvalue()).decode()
            results=[]
            for shift,order,opts in rotations(row['options']):
                text='\n'.join([row['question'],*opts,PROMPT])
                content=[dict(type='image_url',image_url=dict(url=url)),dict(type='text',text=text)]
                for attempt in range(4):
                    try:
                        response=requests.post(cfg['VLM_CHAT_COMPLETIONS_URL'],
                            headers={'Authorization':'Bearer '+cfg['VLM_API_KEY']},
                            json=dict(model=MODEL,messages=[dict(role='user',content=content)],temperature=0,max_tokens=256),
                            timeout=(15,120));response.raise_for_status()
                        v=response.json();answer=v['choices'][0];assert MODEL in v['model']
                        break
                    except (requests.RequestException,ValueError,IndexError,KeyError):
                        if attempt==3:raise RuntimeError('Unable to obtain response '+row['id'])
                        time.sleep(2**attempt)
                raw=answer['message'].get('content') or ''
                m=re.fullmatch(r'\s*([A-D])[.。]?\s*',raw,re.I);slot=ord(m[1].upper())-65 if m else -1
                results.append(dict(shift=shift,order=order,slot=slot if 0<=slot<len(opts) else -1,
                                    text=raw,model=v['model'],usage=v['usage'],finish=answer['finish_reason'],
                                    refusal=answer['message'].get('refusal'),request_id=v.get('id')))
            save(path,dict(binding=binding,results=results,seconds=time.monotonic()-start))
        rows=read(source)
        work(rows[0])
        with ThreadPoolExecutor(max_workers=6) as pool:
            for i,_ in enumerate(pool.map(work,rows[1:]),2):
                if i%50==0:print(split,i,flush=True)
    files={str(p.relative_to(run)):digest(p) for p in sorted(root.glob('*/*.json'))}
    assert len(files)==1663
    save(root/'seal.json',dict(files=files))


if __name__=='__main__':main(Path(sys.argv[1]))
