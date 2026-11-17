"""Prepare public human-tool repair queues and actual V3 candidates without API.

Usage: prepare --preview DIR --base RUN --out NEW_RUN; candidates --out RUN.
Requires completed label repair. Face failures are queued for later pixel-API
localization; limb missing observations reuse exact-kind geometry or one free GPU.
No annotation answers or review boxes enter candidate generation.
"""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import socket
import subprocess
from PIL import Image
from mirrorframe.pipeline_full import atom,jsonl,now,exclusive
from mirrorframe.io import read_jsonl,sha256
from mirrorframe.tool_recovery_v5 import parse_kind,CandidateLocator,contact_sheet


def read(p):return json.loads(Path(p).read_text())


def can_reuse(c,row):
    if c.get('status')!='complete' or c.get('image_sha256')!=row['image_sha256']:return False
    kind,family=parse_kind(row['question']);r=c.get('record',{})
    return r.get('actual_tool') is True and r.get('is_gold') is False and r.get('kind')==kind and r.get('family')==family


def prepare(a):
    preview=Path(a.preview).resolve();base=Path(a.base).resolve();out=Path(a.out).resolve();assert not out.exists()
    summary=read(preview/'summary.json');assert summary['repair_states']['labels']['status']=='complete','freeze only after labels complete'
    assert Path(summary['base'])==base
    inputs={r['question_id']:r for r in read_jsonl(preview/'inputs_provisional.jsonl')};observations=read_jsonl(preview/'observations.jsonl')
    rows=[]
    for r in observations:
        q=inputs[r['question_id']];o=r['observation']
        if q.get('category','human')!='human':continue
        face=q.get('part')=='head' and o.get('status')!='ok'
        missing=o.get('status')=='not_run'
        if not (face or missing):continue
        with Image.open(q['image']) as im:w,h=im.size
        rows.append(dict(id=q['question_id'],question_id=q['question_id'],pair_id=q['pair_id'],image=q['image'],image_sha256=q['image_sha256'],question=q['question'],options=[],category='human',part=q.get('part'),width=w,height=h,route='face_pixel_api' if q.get('part')=='head' else 'limb_v3',prior_status=o.get('status'),evidence_verified=False))
    out.mkdir(parents=True);jsonl(out/'queue.jsonl',rows)
    source=Path(__file__).resolve();resources=Path('artifacts/visual_assistance_prep_v1/resource_map.json').resolve()
    bindings={str(source):sha256(source),str(resources):sha256(resources)}
    for name in ('tool_recovery_v5.py','tool_recovery_v4.py','fixed_tools.py','visual_assistance.py','geometry.py'):
        p=Path('src/mirrorframe')/name;bindings[str(p.resolve())]=sha256(p)
    historical=read(base/'config.json')['dependency_bindings']
    for path,h in bindings.items():
        if path in historical:assert historical[path]==h,'historical detector configuration changed'
    (out/'prepare_full_human_tool_repairs.py.snapshot').write_bytes(source.read_bytes())
    atom(out/'config.json',dict(created=now(),host=socket.gethostname(),base=str(base),preview=str(preview),base_config_sha256=sha256(base/'config.json'),preview_bindings={str(preview/n):sha256(preview/n) for n in ('summary.json','inputs_provisional.jsonl','observations.jsonl')},queue_sha256=sha256(out/'queue.jsonl'),code_bindings=bindings,resources=str(resources),routes=Counter(r['route'] for r in rows),no_api_calls=True,training=False))
    print(str(out),flush=True)


def candidates(a):
    out=Path(a.out).resolve();cfg=read(out/'config.json');base=Path(cfg['base'])
    for p,h in cfg['code_bindings'].items():assert sha256(p)==h
    assert sha256(out/'queue.jsonl')==cfg['queue_sha256']
    assert sha256(base/'config.json')==cfg['base_config_sha256']
    queue=[r for r in read_jsonl(out/'queue.jsonl') if r['route']=='limb_v3'];pending=[];reused=0
    with exclusive(out):
        for row in queue:
            dest=out/'human_candidates'/(row['id']+'.json')
            if dest.exists():continue
            try:kind,family=parse_kind(row['question'])
            except ValueError:
                atom(dest,dict(question_id=row['id'],status='unavailable',failure='unsupported_target_category',public_question=row['question']));continue
            prior=base/'human_candidates'/(row['id']+'.json')
            c=read(prior) if prior.exists() else {}
            if can_reuse(c,row):
                assert sha256(c['sheet'])==c['sheet_sha256']
                atom(dest,dict(c,public_question=row['question'],reused_from=str(prior),reused_sha256=sha256(prior)));reused+=1
            else:pending.append((row,kind,family,dest))
        if not pending:
            atom(out/'candidates_status.json',dict(status='complete',new_computations=0,reused=reused,total=len(queue)));return
        try:
            apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
            cards=subprocess.check_output(['nvidia-smi','--query-gpu=uuid,memory.used','--format=csv,noheader,nounits'],text=True)
            free=[s.split(',')[0].strip() for s in cards.splitlines() if int(s.split(',')[1])<=200 and s.split(',')[0].strip() not in apps]
        except (OSError,subprocess.CalledProcessError):free=[]
        if not free:
            atom(out/'candidates_status.json',dict(status='resource_blocked',pending=len(pending),reused=reused,waiter=False,reason='no_free_gpu'));return
        gpu=free[0];os.environ['CUDA_VISIBLE_DEVICES']=gpu;res=read(cfg['resources']);assert sha256(res['pose']['path'])==res['pose']['sha256']
        locator=CandidateLocator(res['grounding'],res['pose']['path'],device='cuda:0');cache={}
        for i,(row,kind,family,dest) in enumerate(pending):
            assert sha256(row['image'])==row['image_sha256'];key=(row['image_sha256'],kind,family)
            with Image.open(row['image']) as im:
                im=im.convert('RGB')
                if key not in cache:cache[key]=locator.candidates(im,kind,family)
                sheet=dest.with_suffix('.jpg');contact_sheet(im,cache[key],sheet)
            atom(dest,dict(question_id=row['id'],status='complete',record=cache[key],sheet=str(sheet),sheet_sha256=sha256(sheet),public_question=row['question'],image_sha256=row['image_sha256']))
            atom(out/'candidates_status.json',dict(status='running',completed=i+1,total=len(pending),gpu=gpu,pid=os.getpid(),host=socket.gethostname()))
        atom(out/'candidates_status.json',dict(status='complete',new_computations=len(cache),completed=len(pending),reused=reused,gpu=gpu,actual_api_calls=0))


def main():
    p=argparse.ArgumentParser(description=__doc__);s=p.add_subparsers(dest='command',required=True)
    x=s.add_parser('prepare')
    for name in ('preview','base','out'):x.add_argument('--'+name,required=True)
    x=s.add_parser('candidates');x.add_argument('--out',required=True)
    a=p.parse_args();(prepare if a.command=='prepare' else candidates)(a)


if __name__=='__main__':main()
