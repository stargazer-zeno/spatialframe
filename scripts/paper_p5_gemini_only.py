"""Release complete P5 question pairs using only Gemini annotations. Run with a fresh RUN directory.

Reuses frozen photos and Gemini receipts, retries technical/format failures once per item,
and exports complete semantic pairs and a disposition ledger. An explicit abstention is final.
"""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sys

from mirrorframe.io import sha256
from mirrorframe.vlm_review_api import load_config
from paper_p5_consensus import SOURCE, annotate, explicit_choice
from paper_p5_sources import load, store

MODEL = 'gemini-3.8-flash'
PREVIOUS = Path('artifacts/runs/p5_gemini_consensus_20261209T051514Z_pengxingchen-91')


def choice(receipt, row):
    assert receipt['model']==MODEL and receipt['id']==row['id'] and receipt['image_sha256']==row['image_sha256']
    ok=[a for a in receipt['attempts'] if a.get('status')==200]
    if not ok:
        return None
    assert len(ok)==1 and MODEL in ok[0]['model'].lower()
    return explicit_choice(ok[0]['text'],row['options'])


def main(run):
    path=SOURCE/'frozen_drafts.json'
    assert sha256(path)==load(SOURCE/'draft_seal.json')['sha256']==load(PREVIOUS/'protocol.json')['drafts']
    protocol=dict(model=MODEL,minimum_complete_pairs=300,source=sha256(path),worker=sha256(__file__),
                  dependencies={n:sha256(Path('scripts')/n) for n in ('paper_p5_consensus.py','paper_p5_sources.py')},
                  rule='Accept one explicit valid Gemini choice per frame; retain explicit abstentions; retry missing or malformed only for potentially complete pairs.',
                  label_origin='Gemini machine annotation',other_votes_used=False,human_review_required=False)
    if not (run/'protocol.json').exists():
        store(run/'protocol.json',protocol)
    assert load(run/'protocol.json')==protocol
    records=[]
    retry=[]
    bindings={}
    for r in load(path):
        image=SOURCE/r['image']
        assert sha256(image)==r['sha256']
        pair={}
        for frame in ('body','screen'):
            uid=hashlib.sha256((r['key']+'|'+frame).encode()).hexdigest()[:24]
            row=dict(id=uid,image=str(image),image_sha256=r['sha256'],frame=frame,question=r['draft'][frame+'_question'],
                     options=r['draft']['options'] if frame=='body' else ['Left','Right'])
            previous=PREVIOUS/'production'/MODEL/(uid+'.json')
            bindings[uid]=sha256(previous)
            row['choice']=choice(load(previous),row)
            pair[frame]=row
        if all(v['choice']!='?' for v in pair.values()):
            retry.extend(v for v in pair.values() if v['choice'] is None)
        records.append(dict(pair_id=r['key'],family=r['family'],**pair))
    assert len(records)==400 and len(bindings)==800
    initial=sum(all(r[f]['choice'] in list('ABCD') for f in ('body','screen')) for r in records)
    print('initial complete',initial,'retry singletons',len(retry),flush=True)
    cfg=load_config('/root/nas/spatialframe/.env')
    with ThreadPoolExecutor(max_workers=6) as pool:
        for row,rec in zip(retry,pool.map(lambda v:annotate(run,'retry',MODEL,v,cfg,True),retry)):
            row['choice']=choice(rec,row)
    pairs=[];dispositions=[]
    for r in records:
        a,b=(r[f]['choice'] for f in ('body','screen'))
        valid=all(v in list('ABCD') for v in (a,b))
        dispositions.append(dict(pair_id=r['pair_id'],body=a,screen=b,accepted=valid))
        if valid:
            for frame in ('body','screen'):
                v=r[frame]
                v['answer']=v['options'][ord(v['choice'])-65]
            pairs.append(r)
    result=dict(initial_pairs=initial,accepted_pairs=len(pairs),accepted_singletons=2*len(pairs),candidate_pairs=len(records),
                families=Counter(r['family'] for r in pairs),retry_singletons=len(retry),target=300,passed=len(pairs)>=300,
                source_hash=protocol['source'],model=MODEL,label_origin='machine',run=str(run.resolve()))
    for name,value in [('source_receipts',bindings),('pairs',pairs),('dispositions',dispositions),('metrics',result)]:
        p=run/(name+'.json')
        if not p.exists():store(p,value)
        assert load(p)==value
    print(result,flush=True)


if __name__=='__main__':
    main(Path(sys.argv[1]))
