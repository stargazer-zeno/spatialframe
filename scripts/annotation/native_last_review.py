"""Final original-question retry and group acceptance. Run RUN_DIR in the task checkout."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random

from PIL import Image
from mirrorframe import pipeline_full as c
from mirrorframe.annotation_transport import transport_image
from repair_full_annotations import TransportApi, label_pixels_to_normalized
from native_official import A, ROOT, rows
from relabel_official_all import OLD_RUN, V3

FULL=ROOT/'artifacts/runs/20261119T082855Z_pengxingchen-91_native_full_review'
COVER=A/'native_official_full_review_v1'
BLIND="""Independently solve the supplied original question from visible anatomical evidence.
Identify the exact individual, limb and action/negation. Do not substitute screen side for body side.
Return JSON {"answer":"left|right|left_front|right_front|left_hind|right_hind|unknown","reason":"brief visible evidence"}.
If the question is ambiguous or side cannot be resolved, return unknown."""
AUDIT=BLIND+""" Image one is original; image two shows the annotation. Blue denotes the owner,
orange the visible target, green points denote visible support only. Also return boolean geometry_ok:
true only if the overlay identifies the correct owner and exact visible target or correctly leaves an
invisible target unboxed, and points are anatomically plausible. Judge the answer from image one."""
read=lambda p:json.loads(Path(p).read_text())


def main(run):
    run.mkdir(parents=True,exist_ok=True)
    cfg=c.load_config(c.ENV)
    api=TransportApi(cfg,run)
    outcomes=rows(FULL/'outcomes.jsonl')
    packets={r['id']:r for p in (V3,COVER) for r in rows(p/'relabel_queue.jsonl')}
    eligible={r['id'] for r in rows(V3/'train_inputs.jsonl')}
    assert len(outcomes)==len({r['id'] for r in outcomes})==3880
    retry=[x for x in outcomes if x['annotation_outcome'] in ('technical_error_pending','unresolved_after_review')]
    retry.sort(key=lambda x:x['id'] not in eligible)
    assert len(retry)==1253
    bind=dict(source=c.sha256(__file__),deps={str(p):c.sha256(p) for p in (Path(c.__file__),Path(__file__).with_name('repair_full_annotations.py'),Path(__file__).with_name('native_official.py'),Path(transport_image.__code__.co_filename))},upstream={str(p):c.sha256(p) for p in (FULL/'outcomes.jsonl',V3/'relabel_queue.jsonl',COVER/'relabel_queue.jsonl',V3/'train_inputs.jsonl',V3/'train_gold.jsonl')},model=cfg['VLM_MODEL'],base=cfg['VLM_BASE_URL'],seed=20260920)
    protocol=run/'protocol.json'
    if protocol.exists():assert read(protocol)==bind
    else:c.atom(protocol,bind)
    def check_pixels(p):
        assert c.sha256(p['image'])==p['image_sha256']
    def retry_one(x):
        k=x['id'];p=packets[k];check_pixels(p)
        _,w,h=transport_image(p['image'],run/'transport_images')
        prompt=c.LABEL_PROMPT.replace('All coordinates normalized 0..1000.',f'All coordinates in PIXELS on the supplied {w} x {h} image. Return coordinate_space="pixel", image_size=[{w},{h}].')+' Use the exact visible near/far relationships, joints and direction of the torso; do not guess. Return slightly different formatting only if explicitly required above.'
        a=api.call(k,'final_geometry',p,prompt)
        b=api.call(k,'fresh_answer',p,BLIND)
        status='technical_pending';label=None
        if a['status']==b['status']=='ok':
            try:
                label=label_pixels_to_normalized(a['value'],w,h)
                c.validate_label(label,p)
                side=b['value']['answer']
                if side not in {c.norm_answer(o) for o in p['options']}|{'unknown'}:raise ValueError('invalid option')
                status='candidate' if label['status']=='ok' and label['semantic_answer']==side else 'review_unresolved'
            except (KeyError,ValueError,TypeError,AssertionError,IndexError):status='invalid_response_pending'
        c.atom(run/'decisions'/f'{k}.json',dict(id=k,status=status,label=label if status=='candidate' else None,evidence_verified=False,human_review=None))
        return status
    counts=Counter()
    def parallel(fn,seq,phase):
        with ThreadPoolExecutor(4) as pool:
            for i,result in enumerate(pool.map(fn,seq),1):
                counts[str(result)]+=1
                c.atom(run/'status.json',dict(phase=phase,done=i,total=len(seq),counts=counts))
    def oldpath(x):
        return (OLD_RUN if x['annotation_lane']=='running_v3' else FULL)/'items'/x['id']/'annotation.json'
    parallel(retry_one,retry[:1],'smoke')
    parallel(retry_one,retry[1:],'retry_after_smoke')
    labels={};states={}; paths={}
    for x in outcomes:
        k=x['id'];s=x['annotation_outcome']
        if s=='existing_review':states[k]=s;continue
        path=oldpath(x) if s=='machine_agreement_pending_acceptance' else run/'decisions'/f'{k}.json'
        ann=read(path);states[k]=ann['status']
        if ann['status'] in ('provisional','candidate'):
            c.validate_label(ann['label'],packets[k]);labels[k]=ann['label'];paths[k]=path
    rng=random.Random(20260920);groups=[]
    for kind in ('human','animal'):
        keys=[k for k in packets if k in labels and packets[k]['category']==kind]
        for i in range(0,len(keys),20):
            group=keys[i:i+20];groups.append((rng.choice(group),group))
    c.atom(run/'groups.json',groups)
    def audit(k):
        p=packets[k];check_pixels(p);l=labels[k];view=run/'audit_views'/f'{k}.png'
        c.draw_view(p['image'],dict(owner_box=l['owner_box'],target_box=l['target_box'],evidence_boxes=[],points=l['anchor_points']+[v['xy'] for v in l['visible_points']]),view)
        r=api.call(k,'last_acceptance',p,AUDIT,images=[p['image'],str(view)])
        v=r.get('value'); opts={c.norm_answer(o) for o in p['options']}|{'unknown'}
        if r['status']!='ok' or not isinstance(v,dict) or v.get('answer') not in opts or type(v.get('geometry_ok')) is not bool:return 'technical_pending'
        return 'audit_accept' if v['geometry_ok'] and v['answer']==l['semantic_answer'] else 'audit_reject'
    def inspect(k):
        states[k]=audit(k);return states[k]
    parallel(inspect,[k for k,_ in groups],'audit_sample')
    parallel(inspect,[m for k,group in groups if states[k]!='audit_accept' for m in group if m!=k],'audit_expanded')
    for k,group in groups:
        for m in group:
            if states[m] in ('candidate','provisional'):
                assert states[k]=='audit_accept';states[m]='group_accept'
    accepted={k for k,s in states.items() if s in ('existing_review','group_accept','audit_accept')}
    assert set(states)=={o['id'] for o in outcomes}
    c.jsonl(run/'dispositions.jsonl',[dict(**x,final_status=states[x['id']],training_eligible=x['id'] in eligible,label_file=str(paths[x['id']]) if x['id'] in paths else None) for x in outcomes])
    for t in ('inputs','gold'):
        c.jsonl(run/f'train_{t}.jsonl',[r for r in rows(V3/f'train_{t}.jsonl') if r['id'] in accepted])
    c.atom(run/'summary.json',dict(counts=Counter(states.values()),review_accepted=len(accepted),review_accepted_train=len(accepted&eligible),official_sft_pool=len(eligible),evidence_verified=False))
    c.atom(run/'status.json',dict(phase='finished',summary=read(run/'summary.json')))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('run',type=Path);arg=cli.parse_args()
    with c.exclusive(arg.run):main(arg.run.resolve())
