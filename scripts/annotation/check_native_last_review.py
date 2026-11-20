"""Read-only monitor and final receipt check. Run with the last-review run directory."""
import argparse
from collections import Counter
import json
from pathlib import Path
import random

from native_official import rows, A
from mirrorframe.io import sha256
from mirrorframe.pipeline_full import norm_answer

ACCEPT = {'audit_accept','group_accept','existing_review'}


def load(path):
    return json.loads(path.read_text())


def check(run):
    proto=load(run/'protocol.json')
    for filename,h in proto['upstream'].items():
        assert sha256(filename)==h, filename
    history=rows(next(Path(f) for f in proto['upstream'] if f.endswith('outcomes.jsonl')))
    by={r['id']:r for r in history}
    allowed={k for k,r in by.items() if r['annotation_outcome'] in ('unresolved_after_review','technical_error_pending')}
    v3=A/'native_official_v3'
    clean={r['id'] for r in rows(v3/'train_inputs.jsonl')}
    assert len(by)==3880 and len(allowed)==1253 and len(clean)==2152
    decisions={}
    for p in (run/'decisions').glob('*.json'):
        r=load(p);k=r['id'];assert p.stem==k and k in allowed
        if r['status']=='candidate':
            raw=load(run/'items'/k/'final_geometry.json')
            blind=load(run/'items'/k/'fresh_answer.json')
            assert raw['status']==blind['status']=='ok'
            assert raw['value']['semantic_answer']==blind['value']['answer']==r['label']['semantic_answer']
        decisions[k]=r['status']
    info=dict(retry_done=len(decisions),retry_total=len(allowed),retry_counts=dict(Counter(decisions.values())),
              eligible_recovered_candidates=sum(k in clean and v=='candidate' for k,v in decisions.items()))
    if load(run/'status.json').get('phase')!='finished':return info
    assert set(decisions)==allowed
    final=rows(run/'dispositions.jsonl');f={r['id']:r for r in final}
    assert len(final)==len(f)==len(by) and set(f)==set(by)
    labels={k for k,r in by.items() if r['annotation_outcome']=='machine_agreement_pending_acceptance'} | {k for k,v in decisions.items() if v=='candidate'}
    packets=[r for p in (v3,A/'native_official_full_review_v1') for r in rows(p/'relabel_queue.jsonl')]
    options={r['id']:{norm_answer(o) for o in r['options']}|{'unknown'} for r in packets}
    rng=random.Random(20260920);expected=[]
    for cat in ('human','animal'):
        subset=[r['id'] for r in packets if r['id'] in labels and r['category']==cat]
        for i in range(0,len(subset),20):
            group=subset[i:i+20];expected.append([rng.choice(group),group])
    assert expected==load(run/'groups.json')
    for sample,group in expected:
        for k in group:
            status=f[k]['final_status'];p=run/'items'/k/'last_acceptance.json'
            if k!=sample and f[sample]['final_status']=='audit_accept':
                assert status=='group_accept' and not p.exists()
            else:
                reply=load(p);v=reply.get('value')
                opts=options[k]
                if reply['status']!='ok' or not isinstance(v,dict) or type(v.get('geometry_ok')) is not bool or v.get('answer') not in opts:
                    assert status=='technical_pending'
                else:
                    label=load(Path(f[k]['label_file']))['label']
                    assert status==('audit_accept' if v['geometry_ok'] and v['answer']==label['semantic_answer'] else 'audit_reject')
    passed={k for k,r in f.items() if r['final_status'] in ACCEPT}
    for k,r in f.items():
        assert r['training_eligible']==(k in clean)
        if k not in labels:
            assert r['final_status']==decisions.get(k,'existing_review')
    for t in ('inputs','gold'):
        name=f'train_{t}.jsonl'
        assert rows(run/name)==[r for r in rows(v3/name) if r['id'] in passed]
    summary=load(run/'summary.json')
    assert summary['counts']==dict(Counter(r['final_status'] for r in final)) and summary['review_accepted']==len(passed) and summary['review_accepted_train']==len(passed&clean)
    return dict(**info,verified_final=summary)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path)
    print(json.dumps(check(p.parse_args().run),ensure_ascii=False,indent=2))
