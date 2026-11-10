"""Run a versioned train smoke: API plans, actual V4 recovery, offline API audit.

Usage: PYTHONPATH=src python scripts/annotation/run_tool_recovery_v4.py
 prepare|translate|tools|audit|report --out NEW_RUN [--gpu UUID] [--env PATH]
Each phase writes exclusive raw files, preserves failures, and binds inputs and
source. Reuses the preceding fixed 24-source pilot, never reads supervision.
"""
import argparse
from collections import Counter
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import socket
import subprocess
import time

from mirrorframe.io import read_jsonl,write_json,write_jsonl,sha256
from mirrorframe.tool_recovery_v4 import plan,audit,PLAN_PROMPT,AUDIT_PROMPT
from mirrorframe.vlm_review_api import load_config

ROOT=Path('data/annotations/pipeline_1k_v1')


def prepare(out,env,gpu):
    if out.exists():raise ValueError('new directory required')
    cfg=load_config(env);obs={r['question_id']:r for r in read_jsonl(ROOT/'observations.jsonl')}
    source=Path('artifacts/tool_repair_v4_pilot/packet.jsonl');packet=read_jsonl(source)
    assert len(packet)==48 and all(r['split']=='train' for r in packet)
    out.mkdir(parents=True)
    write_jsonl(out/'packet.jsonl',packet)
    write_jsonl(out/'old_observations.jsonl',[obs[r['question_id']] for r in packet])
    (out/'plan_prompt.txt').write_text(PLAN_PROMPT);(out/'audit_prompt.txt').write_text(AUDIT_PROMPT)
    resources=json.loads(Path('artifacts/visual_assistance_prep_v1/resource_map.json').read_text())
    sources=[Path(__file__),Path('src/mirrorframe/tool_recovery_v4.py'),Path('src/mirrorframe/vlm_review_api.py'),Path('src/mirrorframe/fixed_tools.py'),Path('src/mirrorframe/visual_assistance.py')]
    files=[ROOT/'inputs.jsonl',ROOT/'observations.jsonl',source,out/'packet.jsonl',out/'old_observations.jsonl']+sources
    for p in sources:(out/p.name).write_bytes(p.read_bytes())
    write_json(out/'config.json',dict(version='tool_recovery_v4_train_smoke',created_utc=datetime.now(timezone.utc).isoformat(),host=socket.gethostname(),
        model=cfg['VLM_MODEL'],base_url=cfg['VLM_BASE_URL'],gpu=gpu,grounding=resources['grounding'],pose=resources['pose'],
        device='DINO CUDA; RTMW CPU',seed=20260920,queries=len(packet),
        failed_questions=sum(obs[r['question_id']]['observation']['status']!='ok' for r in packet),
        render_variant='V3',bindings={str(p.resolve()):sha256(p) for p in files},
        api_temperature=0,api_max_tokens=1800,api_timeout=cfg.get('VLM_TIMEOUT_SECONDS','60'),
        evidence_verified=False,no_label_inputs=True))


def bound(out,env):
    c=json.loads((out/'config.json').read_text());cfg=load_config(env)
    for p,h in c['bindings'].items():
        if sha256(p)!=h:raise ValueError('bound file changed: '+p)
    if c['model']!=cfg['VLM_MODEL'] or c['base_url']!=cfg['VLM_BASE_URL']:raise ValueError('API identity changed')
    return c,cfg


def state(out,phase,status,**kwargs):
    write_json(out/(phase+'_status.json'),dict(status=status,host=socket.gethostname(),pid=os.getpid(),**kwargs))


def previous(out,phase,file):
    status=json.loads((out/(phase+'_status.json')).read_text())
    if status['status']!='complete' or sha256(out/file)!=status['raw_sha256']:raise ValueError('previous phase incomplete/changed')
    return read_jsonl(out/file)


def translate(out,cfg):
    old={r['question_id']:r for r in read_jsonl(out/'old_observations.jsonl')};n=0
    with (out/'translations.jsonl').open('x') as f:
        for row in read_jsonl(out/'packet.jsonl'):
            if old[row['question_id']]['observation']['status']=='ok':continue
            rec=dict(question_id=row['question_id'],question_version=row['question_version'],translation=plan(cfg,row['question']))
            f.write(json.dumps(rec,ensure_ascii=False)+'\n');f.flush();n+=1
            state(out,'translate','running',records=n);print('translate',n,rec['translation']['status'],flush=True)
    state(out,'translate','complete',records=n,raw_sha256=sha256(out/'translations.jsonl'))


def tools(out,c):
    translations={r['question_id']:r for r in previous(out,'translate','translations.jsonl')}
    gpu=c['gpu']
    memory=subprocess.check_output(['nvidia-smi','--query-gpu=uuid,memory.used','--format=csv,noheader,nounits'],text=True)
    found=[int(line.split(',')[1].strip()) for line in memory.splitlines() if line.split(',')[0].strip()==gpu]
    apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
    if len(found)!=1 or found[0]>200 or any(line.split(',')[0].strip()==gpu for line in apps.splitlines()):raise RuntimeError('specified GPU not free; no waiting or substitution')
    if os.environ.get('CUDA_VISIBLE_DEVICES')!=gpu:raise ValueError('explicit GPU UUID environment required')
    from mirrorframe.tool_recovery_v4 import RecoveryLocator
    from mirrorframe.visual_assistance import render
    from PIL import Image
    if sha256(c['pose']['path'])!=c['pose']['sha256']:raise ValueError('pose weights changed')
    model_files=[p for p in Path(c['grounding']).iterdir() if p.is_file()]
    write_json(out/'model_identity.json',{str(p):dict(size=p.stat().st_size,sha256=sha256(p)) for p in model_files})
    tick=time.monotonic();locator=RecoveryLocator(c['grounding'],c['pose']['path'],device='cuda:0');n=0
    old={r['question_id']:r for r in read_jsonl(out/'old_observations.jsonl')}
    with (out/'observations.jsonl').open('x') as f:
        for row in read_jsonl(out/'packet.jsonl'):
            qid=row['question_id']
            if old[qid]['observation']['status']=='ok':
                rec=dict(old[qid],recovery_action='preserved_original')
            else:
                if sha256(row['image'])!=row['image_sha256']:raise ValueError('image identity changed')
                tr=translations[qid]['translation']
                with Image.open(row['image']) as im:
                    im=im.convert('RGB')
                    if tr['status']=='ok':tool=locator(im,row['question'],tr['value'])
                    else:tool=dict(status='unavailable',observations={},calls=[],is_gold=False,version='visual_assistance_v1',dense_points=[],edges=[],failure_kind='api_plan_failed',error=tr.get('error'),tool_calls=0)
                    view=render(im,tool,'V3',out/'views'/(qid+'.png'))
                    if tool['status']=='ok' and view['fallback']:
                        tool.update(status='unavailable',failure_kind='render_failed')
                rec={k:row[k] for k in ('question_id','question_version','image_sha256','question')}
                rec.update(recovery_action='attempted',evidence_verified=False,observation=dict(status=tool['status'],failure_kind=tool.get('failure_kind'),execution_mode='actual_v4_recovery',tool=tool,view=view))
            f.write(json.dumps(rec,ensure_ascii=False)+'\n');f.flush();n+=1
            state(out,'tools','running',records=n,gpu=gpu);print('tools',n,rec['observation']['status'],flush=True)
    state(out,'tools','complete',records=n,gpu=gpu,worker_seconds=time.monotonic()-tick,raw_sha256=sha256(out/'observations.jsonl'))


def audits(out,cfg):
    records=previous(out,'tools','observations.jsonl');packet={r['question_id']:r for r in read_jsonl(out/'packet.jsonl')};n=0
    with (out/'audits.jsonl').open('x') as f:
        for record in records:
            if record['recovery_action']!='attempted' or record['observation']['status']!='ok':continue
            row=packet[record['question_id']];view=record['observation']['view']
            if sha256(row['image'])!=row['image_sha256'] or sha256(view['image'])!=view['image_sha256']:raise ValueError('audit pixels changed')
            rec=dict(question_id=row['question_id'],audit=audit(cfg,row['image'],view['image'],row['question']))
            f.write(json.dumps(rec,ensure_ascii=False)+'\n');f.flush();n+=1
            state(out,'audit','running',records=n);print('audit',n,rec['audit'].get('value',{}).get('verdict',rec['audit']['status']),flush=True)
    state(out,'audit','complete',records=n,raw_sha256=sha256(out/'audits.jsonl'))


def report(out):
    records=previous(out,'tools','observations.jsonl');ars=previous(out,'audit','audits.jsonl');trs=previous(out,'translate','translations.jsonl')
    old={r['question_id']:r for r in read_jsonl(out/'old_observations.jsonl')}
    packet=read_jsonl(out/'packet.jsonl');assert len(records)==len(packet)==48
    counts=Counter();failures=Counter()
    for r,p in zip(records,packet):
        assert r['question_id']==p['question_id'] and all(r[k]==p[k] for k in ('question_version','image_sha256','question'))
        ob=r['observation'];counts[r['recovery_action']+'/'+ob['status']]+=1
        if r['recovery_action']=='preserved_original':assert ob==old[r['question_id']]['observation']
        if ob['status']!='ok':failures[ob.get('failure_kind')]+=1
        elif r['recovery_action']=='attempted':
            assert ob['tool']['is_gold'] is False and sha256(ob['view']['image'])==ob['view']['image_sha256']
    verdict=Counter(r['audit'].get('value',{}).get('verdict','api_error') if r['audit']['status']=='ok' else 'api_error' for r in ars)
    assert len(ars)==counts['attempted/ok']
    api=[r['translation'] for r in trs]+[r['audit'] for r in ars]
    result=dict(status='complete_train_smoke',counts=dict(counts),failures=dict(failures),offline_api_verdicts=dict(verdict),
        api_requests=len(api),api_seconds=sum(r['seconds'] for r in api),reported_tokens=sum(r.get('raw',{}).get('usage',{}).get('total_tokens',0) or 0 for r in api),
        actual_component_calls=sum(len(r['observation'].get('tool',{}).get('calls',[])) for r in records if r['recovery_action']=='attempted'),
        tools_status=json.loads((out/'tools_status.json').read_text()),
        evidence_verified=False,note='Operational recovery and offline API opinion only; no answer gain or independent localization accuracy. Formal V3 files unchanged. 774-question run not started.')
    write_json(out/'summary.json',result);print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['prepare','translate','tools','audit','report']);p.add_argument('--out',required=True);p.add_argument('--gpu',default='GPU-72f3be6a-e5c2-ba94-bfd8-48a7658e21f2');p.add_argument('--env',default='/root/nas/spatialframe/.env');a=p.parse_args();out=Path(a.out).resolve()
    if a.action=='prepare':prepare(out,a.env,a.gpu)
    else:
        c,cfg=bound(out,a.env)
        try:
            if a.action=='translate':translate(out,cfg)
            elif a.action=='tools':tools(out,c)
            elif a.action=='audit':audits(out,cfg)
            else:report(out)
        except BaseException as exc:
            state(out,a.action,'failed',error=type(exc).__name__)
            raise
