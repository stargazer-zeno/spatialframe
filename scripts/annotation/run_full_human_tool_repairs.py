"""Bounded API selection and independent audit of prepared human tool repairs.

Usage: prepare --run HUMAN_RUN; run --run HUMAN_RUN --scope smoke|full.
Reads public questions and real detector candidates; writes separate api_v1 raw
and observations. No labels, training, GPU, or edits to prior runs. Four workers.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor,as_completed
import importlib.util
import json
from pathlib import Path
import socket
import traceback
import time
from PIL import Image
from mirrorframe import pipeline_full as core
from mirrorframe.io import read_jsonl,sha256
from mirrorframe.tool_recovery_v5 import SELECT_PROMPT,selected_tool
from mirrorframe.visual_assistance import render

spec=importlib.util.spec_from_file_location('repair',Path(__file__).with_name('repair_full_annotations.py'))
repair=importlib.util.module_from_spec(spec);spec.loader.exec_module(repair)


def read(p):return json.loads(Path(p).read_text())


def valid_selection(value,candidates):
    if not isinstance(value,dict):return False
    cid=value.get('candidate_id')
    return 'candidate_id' in value and (cid is None or isinstance(cid,str) and cid in {c['id'] for c in candidates})


def audited(value):
    return isinstance(value,dict) and value.get('verdict')=='pass' and all(value.get(k) is True for k in ('owner_ok','target_ok','anchors_ok'))


def process(api,row,parent,bindings):
    qid=row['id'];p=core.public_packet(row);assert sha256(row['image'])==row['image_sha256']
    result=dict(question_id=qid,status='unavailable',image=row['image'],input_identity=dict(question_id=qid,question=row['question'],image_sha256=row['image_sha256']),evidence_verified=False)
    dest=api.run/'views'/(qid+'.png');generated=False
    if row['route']=='face_pixel_api':
        _,w,h=repair.transport_image(row['image'],api.run/'transport_images')
        prompt=core.TOOL_PROMPT.replace('Coordinates normalized 0..1000.',f'Coordinates are PIXELS of this {w} by {h} image, NOT normalized.')
        prompt=prompt.replace('Use no human skeleton template for animals.','For this human face question, mark the specified person and visible target. You may mark the visible head region as auxiliary evidence, especially when the question references its center. Do not infer or draw hidden anatomy.')
        prompt+=f'\nAlso return coordinate_space="pixel", image_size=[{w},{h}]. x is in [0,{w}], y in [0,{h}]. Origin is top-left. Owner box covers the specified person, target is the requested visible organ. No answer labels.'
        r=api.call(qid,'face_geometry',p,prompt,text=row['question']);result['geometry_origin']='api_pixel_estimate_human_face'
        if r['status']=='ok':
            try:
                v=repair.pixels_to_normalized(r['value'],w,h)
                core.atom(api.run/'items'/qid/'normalized_geometry.json',dict(value=v,pixel_response_sha256=sha256(api.run/'items'/qid/'face_geometry.json')))
                if v['status']=='ok':core.draw_view(row['image'],v,dest);generated=True
                else:result['failure']='no_reliable_geometry'
            except (AssertionError,KeyError,TypeError,ValueError) as e:result['failure']='invalid_geometry:'+repr(e)
        else:result['failure']='api_error'
    else:
        cp=parent/'human_candidates'/(qid+'.json');assert sha256(cp)==bindings[str(cp)]
        c=read(cp);assert c['status']=='complete' and c['image_sha256']==row['image_sha256'] and c['public_question']==row['question']
        assert sha256(c['sheet'])==c['sheet_sha256']
        r=api.call(qid,'candidate_select',p,SELECT_PROMPT,images=[row['image'],c['sheet']],text=row['question'])
        result['geometry_origin']='actual_dino_rtmw'
        if r['status']=='ok' and valid_selection(r['value'],c['record']['candidates']):
            with Image.open(row['image']) as im:
                im=im.convert('RGB');t=selected_tool(c['record'],r['value']['candidate_id'],im.size)
                view=render(im,t,'V3',dest)
            result.update(tool=t,view=view,failure=t.get('failure_kind'))
            generated=t['status']=='ok'
        else:result['failure']='invalid_selection_or_api_error'
    if generated:
        result.update(proposed_image=str(dest),proposed_image_sha256=sha256(dest))
        r=api.call(qid,'render_audit',p,core.AUDIT_PROMPT,images=[row['image'],str(dest)],text=row['question'])
        if r['status']=='ok' and audited(r['value']):result.update(status='ok',image=str(dest),failure=None)
        else:result['failure']='audit_rejected_or_uncertain'
    core.atom(api.run/'items'/qid/'result.json',result);return result


def prepare(parent):
    cfg=read(parent/'config.json');assert read(parent/'candidates_status.json')['status']=='complete'
    assert sha256(parent/'queue.jsonl')==cfg['queue_sha256']
    for p,h in cfg['code_bindings'].items():assert sha256(p)==h
    api=core.load_config(core.ENV);base=read(Path(cfg['base'])/'config.json')
    assert api['VLM_MODEL']==base['model'] and api['VLM_BASE_URL']==base['base_url']
    out=parent/'api_v1';assert not out.exists();out.mkdir()
    rows=read_jsonl(parent/'queue.jsonl');core.jsonl(out/'queue.jsonl',rows)
    files=[Path(__file__).resolve(),Path(repair.__file__).resolve(),Path(core.__file__).resolve(),Path(repair.transport_module.__file__).resolve()]
    files.extend(Path(p) for p in cfg['code_bindings'])
    bindings={str(p):sha256(p) for p in files}
    candidates={str(parent/'human_candidates'/(r['id']+'.json')):sha256(parent/'human_candidates'/(r['id']+'.json')) for r in rows if r['route']=='limb_v3'}
    smoke=[r['id'] for route in ('limb_v3','face_pixel_api') for r in [x for x in rows if x['route']==route][:2]]
    core.atom(out/'config.json',dict(created=core.now(),host=socket.gethostname(),parent=str(parent),parent_config_sha256=sha256(parent/'config.json'),queue_sha256=sha256(out/'queue.jsonl'),model=api['VLM_MODEL'],base_url=api['VLM_BASE_URL'],code_bindings=bindings,candidate_bindings=candidates,smoke_ids=smoke,workers=4,accepted=False,training=False))
    for p in files:(out/(p.name+'.snapshot')).write_bytes(p.read_bytes())
    print(out,flush=True)


def run(parent,scope):
    out=parent/'api_v1';cfg=read(out/'config.json');c=core.load_config(core.ENV)
    assert c['VLM_MODEL']==cfg['model'] and c['VLM_BASE_URL']==cfg['base_url']
    for p,h in cfg['code_bindings'].items():assert sha256(p)==h,'changed code'
    assert sha256(parent/'config.json')==cfg['parent_config_sha256'] and sha256(out/'queue.jsonl')==cfg['queue_sha256']
    rows=read_jsonl(out/'queue.jsonl');rows=[r for r in rows if r['id'] in cfg['smoke_ids']] if scope=='smoke' else rows
    api=repair.TransportApi(c,out);done=[];pending=[]
    for row in rows:
        p=out/'items'/row['id']/'result.json'
        if p.exists():
            r=read(p);assert r['input_identity']==dict(question_id=row['id'],question=row['question'],image_sha256=row['image_sha256']);done.append(r)
        else:pending.append(row)
    def status(state,error=None):core.atom(out/(scope+'_status.json'),dict(status=state,scope=scope,updated=core.now(),total=len(rows),completed=len(done),outcomes=Counter(r['status'] for r in done),error=error,host=socket.gethostname(),pid=__import__('os').getpid()))
    with core.exclusive(out):
        status('running')
        try:
            with ThreadPoolExecutor(max_workers=4) as pool:
                futures=[pool.submit(process,api,r,parent,cfg['candidate_bindings']) for r in pending]
                for f in as_completed(futures):done.append(f.result());status('running')
        except Exception:api.stop.set();status('failed',traceback.format_exc());raise
        status('complete')


def predecessor_state(predecessor):
    status=read(predecessor/'tools_status.json')
    assert status.get('host')==socket.gethostname(),'cannot infer remote writer state'
    pid=status.get('pid');live=False
    if pid:
        try:
            cmd=Path(f'/proc/{int(pid)}/cmdline').read_bytes()
            live=b'repair_full_annotations.py' in cmd and str(predecessor).encode() in cmd
        except FileNotFoundError:pass
    if status['status']=='complete':return 'waiting_for_exit' if live else 'ready'
    if status['status']!='running':raise RuntimeError('predecessor terminal without completion: '+status['status'])
    if not live:raise RuntimeError('predecessor writer missing; inspect, do not restart automatically')
    return 'waiting_for_active_predecessor'


def sequence_impl(parent,after):
    assert after is not None,'sequence requires an existing predecessor run'
    predecessor=Path(after).resolve();out=parent/'api_v1';deadline=time.monotonic()+6*3600
    try:
        errors=0
        while True:
            try:state=predecessor_state(predecessor);errors=0
            except (OSError,json.JSONDecodeError):
                errors+=1
                if errors>3:raise RuntimeError('observation failed; predecessor is not declared stopped')
                state='retrying_predecessor_observation'
            core.atom(out/'sequence_status.json',dict(status=state,updated=core.now(),predecessor=str(predecessor),host=socket.gethostname(),pid=__import__('os').getpid(),new_api_calls_before_ready=0))
            if state=='ready':break
            if time.monotonic()>deadline:raise TimeoutError('six-hour scheduler bound reached; no automatic restart')
            time.sleep(30)
        run(parent,'smoke')
        core.atom(out/'sequence_status.json',dict(status='smoke_complete',updated=core.now(),next_action='Inspect actual smoke observations, then run full; no user approval required',predecessor=str(predecessor)))
    except Exception:
        core.atom(out/'sequence_status.json',dict(status='failed',updated=core.now(),error=traceback.format_exc(),predecessor=str(predecessor)));raise


def sequence(parent,after):
    with core.exclusive(parent/'api_v1'/'scheduler'):
        sequence_impl(parent,after)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=['prepare','run','sequence']);p.add_argument('--run',required=True);p.add_argument('--scope',choices=['smoke','full'],default='smoke');p.add_argument('--after');a=p.parse_args();parent=Path(a.run).resolve()
    prepare(parent) if a.command=='prepare' else sequence(parent,a.after) if a.command=='sequence' else run(parent,a.scope)


if __name__=='__main__':main()
