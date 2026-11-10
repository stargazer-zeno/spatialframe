"""One bounded compensation pass for technical failures, never semantic rejections.

Usage: PYTHONPATH=src python scripts/annotation/repair_tool_recovery_technical_failures.py
 prepare|run|publish --base COMPLETED_V7 --out NEW_RUN. Fresh API uses a square
1000px coordinate frame for failed person localization; all targets still come
from actual RTMW points. Original successful/semantic decisions remain frozen.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
from datetime import datetime,timezone
import json
import math
from pathlib import Path
import socket
import threading
import time
from PIL import Image
import numpy as np
import recover_pipeline_tools as base
from mirrorframe.io import read_jsonl,write_json,write_jsonl,sha256
from mirrorframe.tool_recovery_v4 import api_json,audit
from mirrorframe.tool_recovery_v5 import joint_valid,pose_boxes,contact_sheet,select
from mirrorframe.api_pose_recovery import selected_tool
from mirrorframe.visual_assistance import render
from mirrorframe.vlm_review_api import messages
from mirrorframe.fixed_tools import valid_box

PROMPT='''Locate ONLY the person specified by the current question, not its answer.
This supplied image is exactly 1000 by 1000 pixels, including white letterbox
padding. Return a bounding box in THIS SQUARE IMAGE's pixel coordinates, each
number between 0 and 1000: [xmin,ymin,xmax,ymax]. Enclose the visible specified
person. Respect clothes, position and object/action descriptions. Do not return
body-part coordinates, keypoints, anatomical identity or a left/right answer.
If the person cannot be confidently identified, supported=false, owner_box=null.
Return ONLY JSON with exact fields: {"supported":true,"owner_box":[0,0,1000,1000],
"reason":"at most 40 English words"}. These are machine predictions.'''


def index(path):return {r['question_id']:r for r in read_jsonl(path)}


def eligible(loc,sel,aud):
    if loc['result']['status']=='error':return 'localization_error'
    if sel['result']['status']=='error':return 'selection_error'
    if aud and aud['result']['status']=='error':return 'audit_error'
    return None


def map_owner(value,transform):
    if not isinstance(value,dict) or set(value)!={'supported','owner_box','reason'} or type(value['supported']) is not bool or not isinstance(value['reason'],str):raise ValueError('invalid square localization schema')
    b=value['owner_box']
    if not value['supported']:
        if b is not None:raise ValueError('unsupported requires null box')
        return None
    if not isinstance(b,list) or len(b)!=4 or any(type(x) not in (int,float) for x in b) or not valid_box(b,1000,1000):raise ValueError('invalid square person box')
    w,h=transform['original_size'];nw,nh=transform['resized_size'];px,py=transform['padding']
    owner=[max(0,min(w,(b[0]-px)*w/nw)),max(0,min(h,(b[1]-py)*h/nh)),max(0,min(w,(b[2]-px)*w/nw)),max(0,min(h,(b[3]-py)*h/nh))]
    if not valid_box(owner,w,h):raise ValueError('box lies outside original pixels')
    return owner


def square(image,path):
    w,h=image.size;small=image.copy();small.thumbnail((1000,1000));nw,nh=small.size;px=(1000-nw)//2;py=(1000-nh)//2
    im=Image.new('RGB',(1000,1000),'white');im.paste(small,(px,py));im.save(path)
    return dict(original_size=[w,h],resized_size=[nw,nh],padding=[px,py],square_size=[1000,1000])


def prepare(parent,out,env):
    c,cfg=base.bound(parent,env);assert c['scope']=='full'
    assert json.loads((parent/'publish_status.json').read_text())['status']=='complete'
    ds=base.prior(parent,'report','decisions.jsonl');assert len(ds)==774
    loc=index(parent/'localizations.jsonl');sel=index(parent/'selections.jsonl');aud=index(parent/'audits.jsonl');packet=read_jsonl(parent/'packet.jsonl')
    chosen=[dict(row,technical_failure=reason) for row in packet if (reason:=eligible(loc[row['question_id']],sel[row['question_id']],aud.get(row['question_id'])))]
    assert all(next(d for d in ds if d['question_id']==r['question_id'])['outcome']!='api_passed' for r in chosen)
    out.mkdir(parents=True,exist_ok=False);write_jsonl(out/'packet.jsonl',chosen)
    paths=[parent/x for x in ['config.json','packet.jsonl','localizations.jsonl','candidates.jsonl','selections.jsonl','generated.jsonl','audits.jsonl','decisions.jsonl']]+[Path(__file__),out/'packet.jsonl']
    write_json(out/'config.json',dict(version='tool_recovery_v7_technical_completion_v1',base=str(parent),created_utc=datetime.now(timezone.utc).isoformat(),host=socket.gethostname(),model=c['model'],base_url=c['base_url'],pose=c['pose'],prompt=PROMPT,timeout_seconds=120,attempts_per_failed_component=1,workers=4,
        parent_bindings=c['bindings'],bindings={str(p.resolve()):sha256(p) for p in paths},eligible=len(chosen),eligibility='API status error only; no retry of null, unsupported, pose failure, reject or uncertain',evidence_verified=False))
    (out/'runner_source.py').write_bytes(Path(__file__).read_bytes());base.status(out,'prepare','complete',records=len(chosen));print(len(chosen),'technical failures selected')


def bound(out,env):
    from mirrorframe.vlm_review_api import load_config
    c=json.loads((out/'config.json').read_text());cfg=load_config(env)
    for p,h in {**c['parent_bindings'],**c['bindings']}.items():assert sha256(p)==h,p
    assert cfg['VLM_MODEL']==c['model'] and cfg['VLM_BASE_URL']==c['base_url']
    cfg['VLM_TIMEOUT_SECONDS']='120';return c,cfg


def load_pose(c):
    import onnxruntime as ort
    import cv2
    from rtmlib import RTMPose
    assert sha256(c['pose']['path'])==c['pose']['sha256'];cv2.setNumThreads(2);original=ort.InferenceSession
    def limited(*args,**kwargs):
        opts=kwargs.pop('sess_options',None) or ort.SessionOptions();opts.intra_op_num_threads=4;opts.inter_op_num_threads=1
        return original(*args,sess_options=opts,**kwargs)
    ort.InferenceSession=limited
    try:return RTMPose(c['pose']['path'],model_input_size=(192,256),to_openpose=False,backend='onnxruntime',device='cpu')
    finally:ort.InferenceSession=original


def pose_candidates(im,owner,kind,family,pose):
    w,h=im.size;raw=None;calls=[];indices=(11,12) if family=='hip' else (5,6);x1,y1,x2,y2=owner;dx=(x2-x1)*.1;dy=(y2-y1)*.1
    for box in (owner,[max(0,x1-dx),max(0,y1-dy),min(w,x2+dx),min(h,y2+dy)]):
        tick=time.monotonic();call=dict(tool='rtmw_pose',box=box);calls.append(call)
        try:
            pts,sc=pose(np.array(im)[:,:,::-1].copy(),bboxes=[box]);raw=dict(points=pts[0].tolist(),scores=sc[0].tolist(),box=box);call['status']='ok'
            if all(joint_valid(raw['points'],raw['scores'],j,w,h) for j in indices):break
        except Exception as exc:call.update(status='error',error=repr(exc))
        finally:call['seconds']=time.monotonic()-tick
    parts=pose_boxes(raw['points'],raw['scores'],kind,owner,w,h) if raw else [];parts.sort(key=lambda x:(sum(x['box'][::2]),sum(x['box'][1::2])))
    return dict(kind=kind,family=family,owners=[dict(box=owner,score=None,origin='square_api_person_proposal',raw_pose=raw,anchor_family=family)],candidates=[dict(p,id='C%03d'%(i+1),owner_index=0) for i,p in enumerate(parts)],calls=calls,actual_tool=True,is_gold=False)


def run(out,c,cfg):
    parent=Path(c['base']);loc=index(parent/'localizations.jsonl');can=index(parent/'candidates.jsonl');sel=index(parent/'selections.jsonl');gen=index(parent/'generated.jsonl');aud=index(parent/'audits.jsonl')
    packet=read_jsonl(out/'packet.jsonl');pose=load_pose(c) if any(r['technical_failure']=='localization_error' for r in packet) else None;lock=threading.Lock();(out/'views').mkdir();(out/'inputs').mkdir()
    def work(row):
        q=row['question_id'];assert sha256(row['image'])==row['image_sha256'];record=can[q]['record'];choice=sel[q]['result'];generated=gen[q];calls=[];extra={}
        def call(stage,fn):
            r=fn();calls.append(dict(stage=stage,response=r));return r
        with Image.open(row['image']) as opened:
            im=opened.convert('RGB')
            if row['technical_failure']=='localization_error':
                path=out/'inputs'/(q+'.png');transform=square(im,path);payload=messages(path,row['question']);payload[0]['content']=PROMPT
                proposal=call('square_localization',lambda:api_json(cfg,payload,max_tokens=1800));extra.update(square_image=str(path),square_sha256=sha256(path),transform=transform,localization=proposal)
                owner=None
                if proposal['status']=='ok':
                    try:owner=map_owner(proposal['value'],transform)
                    except ValueError as exc:extra['validation_error']=str(exc)
                extra['mapped_owner']=owner
                if owner is None:return dict(question_id=q,technical_failure=row['technical_failure'],new_calls=calls,outcome='localization_not_recovered',**extra)
                with lock:record=pose_candidates(im,owner,record['kind'],record['family'],pose)
                sheet=out/'inputs'/('candidates_'+q+'.jpg');contact_sheet(im,record,sheet);extra.update(record=record,sheet=str(sheet),sheet_sha256=sha256(sheet))
            else:
                sheet=Path(can[q]['sheet']);assert sha256(sheet)==can[q]['sheet_sha256'];extra.update(record=record,sheet=str(sheet),sheet_sha256=sha256(sheet))
            if row['technical_failure'] in ('localization_error','selection_error'):
                ids=[p['id'] for p in record['candidates']]
                if not ids:return dict(question_id=q,technical_failure=row['technical_failure'],new_calls=calls,outcome='no_real_candidate',**extra)
                choice=call('selection',lambda:select(cfg,row['image'],row['question'],sheet,ids));extra['selection']=choice
                if choice['status']!='ok':return dict(question_id=q,technical_failure=row['technical_failure'],new_calls=calls,outcome='selection_api_error',**extra)
                tool=selected_tool(record,choice['value']['candidate_id'],im.size);view=render(im,tool,'V3',out/'views'/(q+'.png'));generated=dict(question_id=q,tool=tool,view=view)
                if view['fallback'] and tool['status']=='ok':tool.update(status='unavailable',failure_kind='render_failed')
            extra['generated']=generated
            if generated['tool']['status']!='ok':return dict(question_id=q,technical_failure=row['technical_failure'],new_calls=calls,outcome=generated['tool']['failure_kind'],**extra)
            view=generated['view'];assert sha256(view['image'])==view['image_sha256']
            checked=call('audit',lambda:audit(cfg,row['image'],view['image'],row['question']));extra['audit']=checked
            outcome='api_'+checked['value']['verdict'] if checked['status']=='ok' else 'audit_api_error'
            if outcome=='api_pass':outcome='api_passed'
            return dict(question_id=q,technical_failure=row['technical_failure'],new_calls=calls,outcome=outcome,**extra)
    n=0
    with (out/'repairs.jsonl').open('x') as f,ThreadPoolExecutor(max_workers=4) as pool:
        jobs=[pool.submit(work,row) for row in packet]
        for job in as_completed(jobs):
            r=job.result();f.write(json.dumps(r,ensure_ascii=False)+'\n');f.flush();n+=1;base.status(out,'run','running',records=n,total=len(packet));print(n,r['outcome'],flush=True)
    base.status(out,'run','complete',records=n,sha256=sha256(out/'repairs.jsonl'))


def publish(out,c):
    repairs=base.prior(out,'run','repairs.jsonl');parent=Path(c['base']);prior_path=Path('data/annotations/pipeline_1k_tool_recovery_v7_api_pose');prior=read_jsonl(prior_path/'observations.jsonl');source_manifest=json.loads((prior_path/'manifest.json').read_text());assert sha256(prior_path/'observations.jsonl')==source_manifest['observations_sha256']
    rr={r['question_id']:r for r in repairs};assert len(rr)==c['eligible'];final=[];added=0
    for old in prior:
        q=old['question_id']
        if q not in rr:final.append(old);continue
        assert old['observation']['status']!='ok';r=rr[q]
        if r['outcome']=='api_passed':
            g=r['generated'];assert g['tool']['status']=='ok' and r['audit']['status']=='ok' and r['audit']['value']['verdict']=='pass'
            ob=dict(status='ok',failure_kind=None,execution_mode='v7_technical_completion_actual',tool=g['tool'],view=g['view'],quality_status='api_passed',evidence_verified=False);added+=1
        else:ob=dict(old['observation'],technical_completion_failure=r['outcome'])
        final.append(dict(old,observation=ob,technical_completion=dict(run=str(out),outcome=r['outcome'],human_review=None,evidence_verified=False)))
    dest=Path('data/annotations/pipeline_1k_tool_recovery_v7_completed');dest.mkdir(exist_ok=False);write_jsonl(dest/'observations.jsonl',final)
    assert len(final)==2600 and sum(r['observation']['status']=='ok' for r in final)==1826+source_manifest['api_passed_recoveries']+added
    manifest=dict(source_manifest,version='tool_recovery_v7_with_technical_completion',base_manifest=str((prior_path/'manifest.json').resolve()),base_manifest_sha256=sha256(prior_path/'manifest.json'),completion_run=str(out),completion_sha256=sha256(out/'repairs.jsonl'),completion_protocol_sha256=sha256(out/'config.json'),technical_completion_policy='One extra request per failed component, timeout120s; failed person grounding uses explicit 1000px square frame; no retries of semantic negatives',completion_eligible=c['eligible'],completion_added=added,api_passed_recoveries=source_manifest['api_passed_recoveries']+added,remaining_unavailable=source_manifest['remaining_unavailable']-added,observations_sha256=sha256(dest/'observations.jsonl'))
    write_json(dest/'manifest.json',manifest);base.status(out,'publish','complete',manifest=str(dest/'manifest.json'),added=added)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['prepare','run','publish']);p.add_argument('--base');p.add_argument('--out',required=True);p.add_argument('--env',default='/root/nas/spatialframe/.env');a=p.parse_args();out=Path(a.out).resolve()
    if a.action=='prepare':prepare(Path(a.base).resolve(),out,a.env)
    else:
        c,cfg=bound(out,a.env)
        try:
            base.status(out,a.action,'running',records=0)
            if a.action=='run':run(out,c,cfg)
            else:publish(out,c)
        except BaseException as exc:base.status(out,a.action,'failed',error=type(exc).__name__+': '+str(exc));raise
