"""Versioned full annotation repair; no training and no mutation of frozen runs.

Usage: prepare --source RUN --out NEW_RUN [--smoke], then run --out NEW_RUN
--phase labels|tools. Reads original public packets and cached API evidence;
outputs normalized schema records, targeted API completions and pixel-grounded
observations with independent image audits. Final acceptance remains separate.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
import json
from pathlib import Path
import socket
import subprocess
import traceback

from mirrorframe import pipeline_full as old
from mirrorframe.io import read_jsonl, sha256
from mirrorframe.annotation_transport import transport_image
import mirrorframe.annotation_transport as transport_module

ENV='/root/nas/spatialframe/.env'
LABEL_FIX='''Additional strict serialization requirements: anchor_points is an array
of [x,y] arrays, never objects. visible_points entries require name, xy and
visibility="visible". Copy the supplied question EXACTLY. target_description must
not contain left/right or 左/右, including subject-position references: put subject
identification in owner_description instead. Do not change the target or answer to
satisfy formatting. All label geometry remains NORMALIZED 0..1000: [0,0] is the
image top-left and [1000,1000] bottom-right, irrespective of pixel dimensions.
Use uncertain if the visual evidence is insufficient. No prose outside JSON.'''


def read(p):return json.loads(Path(p).read_text())


def normalize_label(value):
    """Only unwrap explicit xy arrays; never infer missing geometry or answers."""
    v=deepcopy(value);changes=[]
    if isinstance(v,dict) and isinstance(v.get('anchor_points'),list):
        for i,p in enumerate(v['anchor_points']):
            if isinstance(p,dict) and isinstance(p.get('xy'),list):
                v['anchor_points'][i]=p['xy'];changes.append(f'anchor_points[{i}].xy')
    return v,changes


def pixels_to_normalized(value,width,height):
    """Convert explicitly declared pixel geometry, rejecting ambiguous conventions."""
    v=deepcopy(value)
    assert v['coordinate_space']=='pixel','coordinate convention not declared'
    assert v['image_size']==[width,height],'image dimensions mismatch'
    def xy(p):
        assert isinstance(p,list) and len(p)==2
        assert all(type(x) in (int,float) for x in p)
        assert 0<=p[0]<=width and 0<=p[1]<=height
        return [p[0]*1000/width,p[1]*1000/height]
    def box(b):
        assert isinstance(b,list) and len(b)==4
        return xy(b[:2])+xy(b[2:])
    if v['status']=='ok':
        v['owner_box']=box(v['owner_box'])
        if v['target_box'] is not None:v['target_box']=box(v['target_box'])
        v['evidence_boxes']=[box(b) for b in v['evidence_boxes']]
        v['points']=[xy(p) for p in v['points']]
    v.pop('coordinate_space');v.pop('image_size');old.validate_tool(v);return v


def label_pixels_to_normalized(value,width,height):
    v,_=normalize_label(value)
    if v['status']!='ok':return v
    assert v['coordinate_space']=='pixel' and v['image_size']==[width,height]
    def xy(p):
        assert isinstance(p,list) and len(p)==2 and all(type(x) in (int,float) for x in p)
        assert 0<=p[0]<=width and 0<=p[1]<=height
        return [p[0]*1000/width,p[1]*1000/height]
    for key in ('owner_box','target_box','head_box'):
        if v.get(key) is not None:
            b=v[key];assert isinstance(b,list) and len(b)==4;v[key]=xy(b[:2])+xy(b[2:])
    v['anchor_points']=[xy(p) for p in v['anchor_points']]
    for p in v['visible_points']:p['xy']=xy(p['xy'])
    v.pop('coordinate_space');v.pop('image_size');return v


class TransportApi(old.Api):
    def call(self,key,stage,packet,prompt,images=None,text=None):
        images=[transport_image(p,self.run/'transport_images')[0] for p in (images or [packet['image']])]
        return super().call(key,stage,packet,prompt,images,text)


class RepairApi(TransportApi):
    """Reuse valid old label stages; retry failed stages with explicit schema only."""
    def __init__(self,cfg,run,source):
        super().__init__(cfg,run);self.source=Path(source)

    def call(self,key,stage,packet,prompt,images=None,text=None):
        if stage not in ('label','verify','resolve'):
            return super().call(key,stage,packet,prompt,images,text)
        previous=self.source/'items'/key/(stage+'.json')
        if previous.exists():
            r=read(previous)
            text0=text if text is not None else json.dumps({k:packet[k] for k in ('question','options','category')},ensure_ascii=False)
            binding=old.digest(dict(text=text0,prompt=prompt,images=[sha256(p) for p in (images or [packet['image']])],model=self.config['VLM_MODEL'],base_url=self.config['VLM_BASE_URL']))
            if r.get('binding')==binding:
                if r['status']=='ok':
                    old.validate_label(r['value'],packet)
                    old.atom(self.run/'items'/key/(stage+'.json'),dict(r,reused_from=str(previous),reused_sha256=sha256(previous)))
                    return r
                if isinstance(r.get('value'),dict):
                    v,changes=normalize_label(r['value'])
                    if changes:
                        try:old.validate_label(v,packet)
                        except (AssertionError,KeyError,TypeError,ValueError):pass
                        else:
                            fixed=dict(r,status='ok',value=v,schema_changes=changes,reused_from=str(previous),reused_sha256=sha256(previous),original_error=r.get('error'),evidence_verified=False)
                            old.atom(self.run/'items'/key/(stage+'.json'),fixed);return fixed
        # New failed-stage requests use explicit transmitted-image pixel coordinates.
        _,w,h=transport_image(packet['image'],self.run/'transport_images')
        pixel_prompt=prompt.replace('All coordinates normalized 0..1000.',f'All coordinates are PIXELS of the supplied {w} by {h} image, not normalized.')
        pixel_prompt+='\n'+LABEL_FIX.split('All label geometry')[0]
        pixel_prompt+=f'\nAlso output coordinate_space="pixel", image_size=[{w},{h}]. Every x is in [0,{w}], every y in [0,{h}]; [0,0] is top-left. Return only JSON. No old answer is provided.'
        r=super().call(key,'pixel_'+stage,packet,pixel_prompt,images,text)
        result=dict(r,evidence_verified=False,geometry_origin='api_pixel_estimate')
        if r['status']=='ok':
            try:
                v=label_pixels_to_normalized(r['value'],w,h)
                old.validate_label(v,packet);result['value']=v
            except (AssertionError,KeyError,TypeError,ValueError) as e:
                result.update(status='error',error='pixel_label_validation:'+repr(e))
        result['pixel_response_sha256']=sha256(self.run/'items'/key/('pixel_'+stage+'.json'))
        old.atom(self.run/'items'/key/(stage+'.json'),result);return result


def tool(api,row):
    key=row['id'];p=old.public_packet(row)
    assert sha256(p['image'])==row['image_sha256']
    # Generated question only is public; no supervision or old geometry enters this request.
    if not p['question']:
        p['question']=read(Path(api.source)/'items'/key/'annotation.json')['question']
    _,w,h=transport_image(row['image'],api.run/'transport_images')
    prompt=old.TOOL_PROMPT.replace('Coordinates normalized 0..1000.',f'Coordinates are PIXELS of the supplied {w} by {h} image, NOT normalized.')
    prompt+=f'\nAlso output coordinate_space="pixel", image_size=[{w},{h}]. Origin [0,0] is top-left; bottom-right is [{w},{h}]. Every x must be in [0,{w}], every y in [0,{h}]. Use [xmin,ymin,xmax,ymax] boxes. Locate the whole animal owner, not just its head. Return only JSON.'
    r=api.call(key,'pixel_geometry',p,prompt,text=p['question'])
    result=dict(id=key,status='unavailable',image=p['image'],geometry_origin='api_pixel_estimate',evidence_verified=False)
    if r['status']=='ok':
        try:
            v=pixels_to_normalized(r['value'],w,h)
            old.atom(api.run/'items'/key/'normalized_geometry.json',dict(value=v,source_sha256=sha256(api.run/'items'/key/'pixel_geometry.json'),transform='x*1000/width,y*1000/height'))
            if v['status']=='ok':
                dest=api.run/'views'/(key+'.png');old.draw_view(p['image'],v,dest)
                a=api.call(key,'pixel_audit',p,old.AUDIT_PROMPT,images=[p['image'],str(dest)],text=p['question'])
                result.update(proposed_image=str(dest),proposed_image_sha256=sha256(dest))
                if a['status']=='ok' and a['value'].get('verdict')=='pass' and all(a['value'].get(k) is True for k in ('owner_ok','target_ok','anchors_ok')):
                    result.update(status='ok',image=str(dest))
                else:result['failure']='audit_rejected_or_uncertain'
            else:result['failure']='no_reliable_geometry'
        except (AssertionError,KeyError,TypeError,ValueError) as e:result['failure']='invalid_geometry:'+repr(e)
    else:result['failure']='api_error'
    old.atom(api.run/'items'/key/'tool.json',result);return result


def pointset_compatible(a,b):
    if old.compatible(a,b):return True
    return len(b['anchor_points'])==2 and old.compatible(a,dict(b,anchor_points=list(reversed(b['anchor_points']))))


def annotate(api,row):
    result=old.annotate(api,row)
    if result['status']=='unresolved':
        values=[]
        for stage in ('label','verify','resolve'):
            path=api.run/'items'/row['id']/(stage+'.json')
            if path.exists():
                record=read(path)
                if record['status']=='ok' and record['value']['status']=='ok':values.append((stage,record['value']))
        for i,(pa,a) in enumerate(values):
            for pb,b in values[i+1:]:
                if pointset_compatible(a,b):
                    old.atom(api.run/'items'/row['id']/'pre_anchor_order_annotation.json',result)
                    result=dict(result,status='provisional',label=b,reason='independent_labels_agree_unordered_anchor_pair',agreement_stages=[pa,pb])
                    old.atom(api.run/'items'/row['id']/'annotation.json',result);return result
    return result


def prepare(args):
    out=Path(args.out).resolve();assert not out.exists();source=Path(args.source).resolve()
    config,cfg=old.check_run(source,ENV)
    packet=read_jsonl(source/'packet.jsonl')
    diagnostics=read_jsonl('artifacts/pipeline_full_v1/reconciliation_v1/diagnostics.jsonl')
    labelids={x['id'] for x in diagnostics if x['primary_reason']=='technical_failure'}
    toolids={x['id'] for x in diagnostics if x.get('tool_status')=='unavailable'}
    labelids.update(x['id'] for x in read('artifacts/pipeline_full_v1/anchor_order_diagnosis.json')['reversal_only_matches'])
    labels=[r for r in packet if r['id'] in labelids];tools=[r for r in packet if r['id'] in toolids]
    if args.smoke:
        labels=labels[:8]
        selected=[]
        for reason,n in [('audit_reject',8),('invalid_geometry:',2),('api_error',2)]:
            ids=[d['id'] for d in diagnostics if d.get('tool_failure_detail')==reason][:n]
            selected.extend(r for r in packet if r['id'] in ids)
        tools=selected
    out.mkdir(parents=True);old.jsonl(out/'labels_queue.jsonl',labels);old.jsonl(out/'tools_queue.jsonl',tools)
    deps={str(Path(__file__).resolve()):sha256(__file__),str(Path(old.__file__).resolve()):sha256(old.__file__),str(Path(transport_module.__file__).resolve()):sha256(transport_module.__file__)}
    old.atom(out/'config.json',dict(created=old.now(),host=socket.gethostname(),source=str(source),source_config_sha256=sha256(source/'config.json'),model=config['model'],base_url=config['base_url'],scope='smoke' if args.smoke else 'full',code_bindings=deps,queue_bindings={x:sha256(out/x) for x in ['labels_queue.jsonl','tools_queue.jsonl']},source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),labels=len(labels),tools=len(tools),workers=4,training=False))
    (out/'repair_full_annotations.py.snapshot').write_bytes(Path(__file__).read_bytes());print(out,flush=True)


def run(args):
    out=Path(args.out).resolve();c=read(out/'config.json');cfg=old.load_config(ENV)
    assert c['model']==cfg['VLM_MODEL'] and c['base_url']==cfg['VLM_BASE_URL']
    for p,h in c['code_bindings'].items():assert sha256(p)==h,'changed code'
    for p,h in c['queue_bindings'].items():assert sha256(out/p)==h,'changed queue'
    assert sha256(Path(c['source'])/'config.json')==c['source_config_sha256']
    rows=read_jsonl(out/(args.phase+'_queue.jsonl'));api=RepairApi(cfg,out,c['source'])
    filename='annotation.json' if args.phase=='labels' else 'tool.json'
    finished=[read(out/'items'/r['id']/filename) for r in rows if (out/'items'/r['id']/filename).exists()]
    pending=[r for r in rows if not (out/'items'/r['id']/filename).exists()]
    def status(state,error=None):old.atom(out/(args.phase+'_status.json'),dict(status=state,updated=old.now(),total=len(rows),completed=len(finished),outcomes=Counter(r['status'] for r in finished),error=error,pid=__import__('os').getpid(),host=socket.gethostname()))
    with old.exclusive(out):
        status('running')
        try:
            with ThreadPoolExecutor(max_workers=4) as pool:
                futures=[pool.submit(annotate if args.phase=='labels' else tool,api,r) for r in pending]
                for f in as_completed(futures):
                    finished.append(f.result());status('running')
        except Exception:
            api.stop.set();status('failed',traceback.format_exc());raise
        status('complete')


def main():
    p=argparse.ArgumentParser(description=__doc__);s=p.add_subparsers(dest='command',required=True)
    a=s.add_parser('prepare');a.add_argument('--source',required=True);a.add_argument('--out',required=True);a.add_argument('--smoke',action='store_true')
    a=s.add_parser('run');a.add_argument('--out',required=True);a.add_argument('--phase',choices=['labels','tools'],required=True)
    args=p.parse_args();(prepare if args.command=='prepare' else run)(args)


if __name__=='__main__':main()
