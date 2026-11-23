"""Build training-only Gemini demonstrations and paired frozen student trajectories.

Run with RUN and prepare, smoke, or full. Raw attempts and tool results live on NAS;
the final manifests identify policy input separately from targets and dispositions.
"""
import argparse
import json
import random
import shutil
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from PIL import Image
from native_answer_rl import INIT, bounds, forward, model_and_processor, native_tool, read, read_jsonl, sha256, tools_stage, write_jsonl

OLD=Path('artifacts/runs/native_answer_rl_20261121T060227Z_pengxingchen-91')
DATA=Path('data/annotations/native_final_review_v2')
FIRST='Choose your action for this image question. If confident return {"action":"answer","answer":"OPTION_LETTER"}. If a marked view of the target would help return {"action":"tool"}.'
LAST='After requesting one target observation, answer the original question. Return {"answer":"OPTION_LETTER"}.'
T=native_tool()
atom=T.core.atom


def prepare(run):
    run.mkdir(parents=True,exist_ok=False)
    cfg=T.core.load_config(T.core.ENV)
    assert cfg['VLM_MODEL']=='gemini-3.8-flash'
    bindings=read(Path('reports/native_answer_rl_v1/bindings.json'))
    assert sha256(OLD/'routes.jsonl')==bindings['routes.jsonl']
    rows=read_jsonl(OLD/'routes.jsonl')
    refs={r['id']:r for r in read_jsonl(DATA/'train_inputs.jsonl')}
    source=read_jsonl(DATA/'sources.jsonl')
    held=[r for r in read_jsonl(Path('data/annotations/native_official_v3/sources.jsonl')) if r['split']!='train']
    for k in ('id','image_sha256','source_group'):
        assert not {r[k] for r in source}&{r[k] for r in held}
    assert len(rows)==len(refs)==len(source)==2247
    random.Random(20260920).shuffle(rows)
    groups={}
    inventory=[]
    for r in rows:
        k=r['id']
        assert all(r[f]==v for f,v in refs[k].items()) and sha256(r['image'])==r['image_sha256']
        candidate=OLD/'human_candidates'/(k+'.json')
        if candidate.exists():
            record=read(candidate)
            assert record['image_sha256']==r['image_sha256'] and record['public_question']==r['question'] and sha256(record['sheet'])==record['sheet_sha256']
            dest=run/'human_candidates'/candidate.name
            dest.parent.mkdir(exist_ok=True)
            shutil.copyfile(candidate,dest)
        groups.setdefault((r['category'],len(r['options'])),[]).append(k)
        inventory.append(dict(id=k,direct=True,prior_requested=r['requested'],candidate=candidate.exists(),gemini_observation_needed=True))
    write_jsonl(run/'inventory.jsonl',inventory)
    write_jsonl(run/'queue.jsonl',rows)
    atom(run/'protocol.json',dict(model=cfg['VLM_MODEL'],base_url=cfg['VLM_BASE_URL'],smoke=[k for ids in groups.values() for k in ids[:4]],queue=sha256(run/'queue.jsonl'),runner=sha256(__file__),old_routes=bindings['routes.jsonl'],init=sha256(INIT/'adapter_model.safetensors'),first=FIRST,last=LAST))


def execute(run,stage):
    import torch
    cfg=read(run/'protocol.json')
    expected=read(run/'full_execution.json')['runner'] if stage=='full' and (run/'full_execution.json').exists() else cfg['runner']
    assert expected==sha256(__file__) and cfg['queue']==sha256(run/'queue.jsonl')
    rows=[r for r in read_jsonl(run/'queue.jsonl') if stage=='full' or r['id'] in cfg['smoke']]
    write_jsonl(run/'packet.jsonl',rows)
    if any(r['route']=='limb_v3' and not (run/'human_candidates'/(r['id']+'.json')).exists() for r in rows):
        # Release all CUDA contexts and detector allocations before the long API phase.
        subprocess.run([sys.executable,__file__,str(run),'detect'],check=True)
    tools_stage(run,'api')
    api=T.CachedTransport(T.core.load_config(T.core.ENV),run)
    def teacher(r):
        key=r['id']; prompt='\n'.join([r['question'],*r['options']])
        first=api.call(key,'teacher_action',r,FIRST,text=prompt)
        v=first.get('value') or {}
        act=v.get('action') if isinstance(v,dict) else None
        obs=read(run/'results'/(key+'.json'))['observation']
        result=v.get('answer') if act=='answer' else None
        if act=='tool':
            available=obs['status']=='ok'
            imgs=[r['image'],obs['image']] if available else [r['image']]
            second=api.call(key,'teacher_final',r,LAST,images=imgs,text=prompt+'\nObservation: '+('marked image attached' if available else 'unavailable; original image'))
            sv=second.get('value') or {}
            result=sv.get('answer') if isinstance(sv,dict) else None
        atom(run/'teachers'/(key+'.json'),dict(action=act,answer=result,valid=isinstance(result,str) and result in list('ABCD'[:len(r['options'])])))
    with ThreadPoolExecutor(max_workers=4) as pool:list(pool.map(teacher,rows))
    gold={r['id']:r['answer'] for r in read_jsonl(DATA/'train_gold.jsonl')}
    missing=[r for r in rows if not (run/'student'/(r['id']+'.json')).exists()]
    if missing:
        model,proc=model_and_processor(INIT)
        with torch.inference_mode():
            for r in missing:
                k=r['id'];obs=read(run/'results'/(k+'.json'))['observation']
                logits=r['logits']; crop=None
                if obs['status']=='ok':
                    assert sha256(obs['image'])==obs['proposed_image_sha256']
                    with Image.open(r['image']) as im:crop=bounds(r,obs,run,im.size)
                    logits=forward(model,proc,dict(r,image=obs['image'],crop=crop)).tolist()
                atom(run/'student'/(k+'.json'),dict(logits=logits,crop=crop))
    counters=Counter(); demos=[];hard=[];ledger=[];inputs=[]
    for r in rows:
        k=r['id']; obs=read(run/'results'/(k+'.json'))['observation']; t=read(run/'teachers'/(k+'.json')); s=read(run/'student'/(k+'.json'))
        pred=lambda z:'ABCD'[z.index(max(z))]
        a,b=pred(r['logits']),pred(s['logits']); y=gold[k]; ok=obs['status']=='ok'
        state='fixed' if a!=y and b==y else 'broken' if a==y and b!=y else 'both_right' if a==y else 'both_wrong'
        counters[state]+=1
        inputs.append(dict(id=k,image=r['image'],question=r['question'],options=r['options'],observation=obs['image'] if ok else None,crop=s['crop']))
        if state=='fixed':
            source='teacher' if t['action']=='tool' and t['answer']==y else 'forced_student'
            demos.append(dict(id=k,action='tool',answer=y,source=source))
        elif a==y:
            demos.append(dict(id=k,action='answer',mask_action=ok and b==y,answer=y,source='direct_student'))
        if a!=y or a!=b:hard.append(dict(id=k,answer=y))
        ledger.append(dict(id=k,category=r['category'],direct=a,tool_answer=b,status=obs['status'],failure=obs.get('failure'),teacher=t,state=state))
    out=run/stage;out.mkdir(exist_ok=True)
    for name,data in [('inputs',inputs),('demos',demos),('hard',hard),('ledger',ledger)]:write_jsonl(out/(name+'.jsonl'),data)
    atom(out/'summary.json',dict(counts=counters,total=len(rows),demos=len(demos),hard=len(hard),teacher_valid=sum(x['teacher']['valid'] for x in ledger)))
    print(read(out/'summary.json'),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);p.add_argument('stage',choices=['prepare','smoke','full','detect']);a=p.parse_args()
    if a.stage=='prepare':prepare(a.run.resolve())
    elif a.stage=='detect':tools_stage(a.run.resolve(),'candidates')
    else:
        with T.core.exclusive(a.run):execute(a.run.resolve(),a.stage)
