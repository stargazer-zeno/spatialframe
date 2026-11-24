"""Independently verify and compact the 610-source training replication.

Usage: audit_animal_blind_replication.py RUN OUTPUT. Reads frozen raw API responses,
original question-target geometry, two sets of pre-label predictions, training labels
and final unittest log; produces release TSV, label-free evidence, audit and resources.
"""
import argparse
from collections import Counter
import csv
import gzip
import hashlib
import json
from pathlib import Path
import re
import shutil

import numpy as np
from mirrorframe.io import sha256
from mirrorframe.pipeline_full import atom, digest


def read(path):
    return json.loads(Path(path).read_bytes())


def anatomy(option):
    words=re.findall(r'[a-z]+',option.lower())
    side=[x for x in words if x in ('right','left')]
    region=['front' if x in ('fore','front') else 'hind' for x in words
            if x in ('fore','front','back','hind','posterior','rear')]
    return side[0]+'_'+region[0] if len(side)==len(region)==1 else None


def scores(rows,arm):
    diffs=[int(e['after_'+arm]==e['gold'])-int(e[arm]==e['gold']) for e in rows]
    expected=dict(before=sum(e[arm]==e['gold'] for e in rows),after=sum(e['after_'+arm]==e['gold'] for e in rows),
                  fix=diffs.count(1),harm=diffs.count(-1),pp=100*sum(diffs)/len(diffs))
    assert len({r['source_group'] for r in rows})==len(rows)
    n=len(rows);idx=np.random.default_rng(20260920).integers(0,n,(2000,n))
    expected['ci95_pp']=np.percentile(np.array(diffs)[idx].mean(1)*100,[2.5,97.5]).tolist()
    return expected


def check_panel(run, rows, predictions, public, gold, protocol, skip_missing):
    keys=('left_front','right_front','left_hind','right_hind')
    assert [r['id'] for r in rows]==[r['id'] for r in predictions]
    ledger=[];calls=[];usage=Counter()
    for row,pred in zip(rows,predictions):
        k=row['id']; image=row['image'];box=row['box']; dest=run/'items'/k
        assert sha256(image)==row['image_sha256']
        assert all(sha256(p)==v for p,v in row['tool_files'].items())
        if box is not None:
            raw_geo=next(Path(p) for p in row['tool_files'] if Path(p).name=='pixel_geometry.json')
            v=read(raw_geo)['value'];w,h=v['image_size']
            assert v['coordinate_space']=='pixel' and v['target_visibility']=='visible'
            assert np.allclose([coord*1000/(h if i%2 else w) for i,coord in enumerate(v['target_box'])],box,rtol=0,atol=1e-7)
        receipt=dest/'blind_pose.json';points={};n_attempts=0
        if box is None and skip_missing:
            assert not receipt.exists() and not list((dest/'blind_pose_attempts').glob('*.json'))
            assert pred['pose_status']=='not_requested_no_eligible_target' and pred['receipt_sha256'] is None
        else:
            assert sha256(row['transport'])==row['transport_sha256']
            record=read(receipt);assert sha256(receipt)==pred['receipt_sha256']
            expected_binding=digest(dict(text=protocol['text'],prompt=protocol['prompt'],images=[row['transport_sha256']],
                                   model=protocol['model'],base_url=protocol['base_url']))
            assert record['binding']==expected_binding and record['evidence_verified'] is False
            attempts=[read(p) for p in (dest/'blind_pose_attempts').glob('*.json')]
            n_attempts=len(attempts);assert 1<=n_attempts<=3
            assert all(a['binding']==expected_binding for a in attempts);calls.extend(attempts)
            if record['status']=='ok':
                raw=record['raw']['choices'][0]['message']['content'].strip()
                if raw.startswith('```'):
                    raw=raw.split('\n',1)[1].rsplit('```',1)[0]
                data=json.loads(raw)
                assert data==record['value'] and record['http_status']==200
                if pred['pose_status']!='invalid_pose_schema':
                    assert set(data)=={'subject_status',*keys}
                    points={k:data[k] for k in keys if data[k] is not None}
                    assert all(len(xy)==2 and all(type(v) in (int,float) and 0<=v<=1000 for v in xy) for xy in points.values())
            assert points==pred['points']
        matches=[]
        if box:
            x1,y1,x2,y2=box
            matches=[name for name,(x,y) in points.items() if x1<=x<=x2 and y1<=y<=y2]
        sem=list(map(anatomy,row['options']))
        choice=sem.index(matches[0]) if len(matches)==1 and len(sem)==4 and set(sem)==set(keys) else None
        assert pred['match']==choice
        e=public[k]
        assert e['image_sha256']==row['image_sha256'] and e['source_group']==row['source_group']
        assert not {'gold','answer','scores','direct','parent','question','options'}&set(e)
        assert e['paw_centers']==points and e['target_box']==box and e['unique_match_option']==choice
        assert e['matched_anatomy']==(None if choice is None else sem[choice]) and e['pose_receipt_sha256']==pred['receipt_sha256']
        entry=dict(id=k,source_group=row['source_group'],image_sha256=row['image_sha256'],panel=e['stage'],
            target_status=row['target_status'],pose_status=pred['pose_status'],landmarks=len(points),
            match=choice,semantic=e['matched_anatomy'],parent=row['parent'],direct=row['direct'],
            after_parent=row['parent'] if choice is None else choice,after_direct=row['direct'] if choice is None else choice,
            gold=gold[k],disposition=pred['reason'],request_attempts=n_attempts)
        assert entry['after_parent']==pred['augmented_parent'] and entry['after_direct']==pred['augmented_direct']
        ledger.append(entry)
    for a in calls:
        usage.update({k:v for k,v in a.get('raw',{}).get('usage',{}).items() if isinstance(v,int)})
    cost=dict(attempts=len(calls),http=dict(Counter(str(a.get('http_status')) for a in calls)),usage=dict(usage))
    return ledger,cost


def audit(run,out):
    frozen=read(run/'predictions_freeze.json');proto=read(run/'protocol.json')
    assert read(run/'status.json')['status']=='complete'
    assert all(sha256(p)==h for p,h in proto['bindings'].items())
    assert sha256(run/'queue.json')==proto['queue'] and sha256(run/'predictions.json')==frozen['replication']
    assert sha256(run/'public_evidence.json')==frozen['public_evidence'] and sha256(run/'protocol.json')==frozen['protocol']
    original=next(Path(p).parent for p in proto['bindings'] if Path(p).name=='predictions.json')
    assert sha256(original/'predictions.json')==frozen['pilot']
    released=read(run/'public_evidence.json');pub={r['id']:r for r in released}
    assert len(pub)==674 and all(r['evidence_verified'] is False for r in released)
    target=Path('data/annotations/native_final_review_v2/train_gold.jsonl')
    gold={v['id']:'ABCD'.index(v['answer']) for v in map(json.loads,target.read_text().splitlines())}
    saved=read(run/'metrics.json');assert saved['train_labels']==sha256(target)
    pilot,pc=check_panel(original,read(original/'queue.json'),read(original/'predictions.json'),pub,gold,read(original/'protocol.json'),False)
    followup,fc=check_panel(run,read(run/'queue.json'),read(run/'predictions.json'),pub,gold,proto,True)
    assert hashlib.sha256('\n'.join(r['id'] for r in followup).encode()).hexdigest()==proto['ordered_ids_sha256']
    assert fc['attempts']==saved['replication_cost']['attempts'] and fc['usage']==saved['replication_cost']['usage']
    assert pc['attempts']==saved['pilot_cost']['attempts'] and pc['usage']==saved['pilot_cost']['usage']
    assert len(followup)==610 and len(pilot)==64
    assert not {r['source_group'] for r in pilot}&{r['source_group'] for r in followup}
    checks={}
    for name,rows in [('replication',followup),('combined',pilot+followup)]:
        summary=saved[name];assert len(rows)==summary['rows']
        assert len({r['source_group'] for r in rows})==summary['sources']
        assert sum(e['match']==e['gold'] for e in rows)==summary['match_correct']
        assert sum(e['match'] is not None for e in rows)==summary['match_total']
        checks[name]={}
        for arm in ('direct','parent'):
            got=scores(rows,arm)
            assert all(np.allclose(v,summary['comparisons'][arm][k]) for k,v in got.items())
            checks[name][arm]=got
    ut=run/'final_unittest.log';log=ut.read_text()
    assert '\nOK' in log and '\nFAILED' not in log
    n=int(re.search(r'Ran (\d+) tests?',log)[1])
    out.mkdir(parents=True,exist_ok=True)
    with (out/'questions.tsv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(followup[0]),delimiter='\t',lineterminator='\n')
        writer.writeheader();writer.writerows(pilot+followup)
    for name in ('protocol.json','predictions_freeze.json','metrics.json'):
        shutil.copy2(run/name,out/name)
    for name in ('predictions.json','public_evidence.json'):
        (out/(name+'.gz')).write_bytes(gzip.compress((run/name).read_bytes(),mtime=0))
    atom(out/'audit.json',dict(checks=checks,primary='replication610',pilot_cost=pc,replication_cost=fc,
           unique_sources=674,tests=n,final_tests_sha256=sha256(ut),auditor_sha256=sha256(__file__),evidence_verified=False))
    atom(out/'resources.json',dict(nas_run=str(run),nas_pilot_run=str(original),source_commit=proto['source_commit'],
         rows=dict(pilot=64,replication=610),files={p.name:sha256(p) for p in [run/n for n in
              ('protocol.json','queue.json','predictions.json','public_evidence.json','predictions_freeze.json',
               'scored_replication.json','metrics.json','final_unittest.log','collect.log','score.log')]},
         request_receipts='items/<question id>/blind_pose.json',attempts='items/<question id>/blind_pose_attempts/*.json',
         output_roles={'public_evidence.json.gz':'deployable training inputs; no gold','questions.tsv':'scored QA ledger; contains gold'},
         billed_currency_amount=None))
    print(json.dumps(dict(tests=n,checks=checks,cost=fc,source_commit=proto['source_commit']),ensure_ascii=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path);parser.add_argument('out',type=Path)
    args=parser.parse_args();audit(args.run.resolve(),args.out)
