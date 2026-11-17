"""Fresh blind pixel-coordinate verification of frozen unit-conflict candidates.

Usage: prepare --plan PLAN_JSON --queue QUEUE_JSONL --out NEW_RUN; run --out RUN.
Old answers and guessed converted boxes are never provided to the API. Two blind
passes plus at most one resolver; outputs remain provisional until final review.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor,as_completed
import importlib.util
import json
from pathlib import Path
import socket
import traceback
from mirrorframe import pipeline_full as core
from mirrorframe.io import read_jsonl,sha256

spec=importlib.util.spec_from_file_location('repair',Path(__file__).with_name('repair_full_annotations.py'))
repair=importlib.util.module_from_spec(spec);spec.loader.exec_module(repair)


def read(p):return json.loads(Path(p).read_text())


def pixel_prompt(prompt,w,h):
    text=prompt.replace('All coordinates normalized 0..1000.',f'All coordinates are PIXELS of the supplied {w} by {h} image, not normalized.')
    text=text.replace('"owner_box":[0,0,1000,1000]',f'"owner_box":[0,0,{w},{h}]')
    return text+'\n'+repair.LABEL_FIX.split('All label geometry')[0]+f'\nAlso return coordinate_space="pixel", image_size=[{w},{h}]. x is in [0,{w}], y in [0,{h}]; [0,0] is top-left. Return only JSON. No prior answer or reviewed geometry is supplied.'


class FreshApi(repair.TransportApi):
    """No legacy label lookup. Reuse only this run's identical request bindings."""
    def call(self,key,stage,packet,prompt,images=None,text=None):
        assert stage in ('label','verify','resolve')
        _,w,h=repair.transport_image(packet['image'],self.run/'transport_images')
        r=super().call(key,'pixel_'+stage,packet,pixel_prompt(prompt,w,h),images,text)
        result=dict(r,geometry_origin='api_pixel_estimate',legacy_label_reused=False,evidence_verified=False)
        if r['status']=='ok':
            try:
                v=repair.label_pixels_to_normalized(r['value'],w,h);core.validate_label(v,packet);result['value']=v
            except (AssertionError,KeyError,TypeError,ValueError) as e:result.update(status='error',error='pixel_label_validation:'+repr(e))
        result['pixel_response_sha256']=sha256(self.run/'items'/key/('pixel_'+stage+'.json'))
        core.atom(self.run/'items'/key/(stage+'.json'),result);return result


def prepare(a):
    out=Path(a.out).resolve();assert not out.exists();plan=read(a.plan)
    assert sha256(a.queue)==plan['queue_sha256']
    source=Path(plan['source']);previous=Path(plan['previous_repair']);status=read(previous/'labels_status.json')
    assert status['status']=='complete' and sha256(previous/'labels_status.json')==plan['completed_labels_status_sha256']
    c=read(source/'config.json');env=core.load_config(core.ENV)
    assert env['VLM_MODEL']==c['model'] and env['VLM_BASE_URL']==c['base_url']
    rows=read_jsonl(a.queue);assert len(rows)==plan['queue_count'] and len({r['id'] for r in rows})==len(rows)
    allowed={'id','image','image_sha256','question','options','category','width','height','question_origin'}
    assert all(set(r)<=allowed and r['question'].strip() for r in rows)
    out.mkdir(parents=True);core.jsonl(out/'queue.jsonl',rows)
    files=[Path(__file__).resolve(),Path(repair.__file__).resolve(),Path(core.__file__).resolve(),Path(repair.transport_module.__file__).resolve()]
    core.atom(out/'config.json',dict(created=core.now(),host=socket.gethostname(),source=str(source),previous_repair=str(previous),plan=str(Path(a.plan).resolve()),plan_sha256=sha256(a.plan),queue_sha256=sha256(out/'queue.jsonl'),model=c['model'],base_url=c['base_url'],code_bindings={str(p):sha256(p) for p in files},workers=4,legacy_label_reuse=False,semantic_resolve_passes=1,accepted=False,training=False))
    for p in files:(out/(p.name+'.snapshot')).write_bytes(p.read_bytes())
    print(out,flush=True)


def run(out):
    cfg=read(out/'config.json');env=core.load_config(core.ENV)
    assert cfg['model']==env['VLM_MODEL'] and cfg['base_url']==env['VLM_BASE_URL']
    for p,h in cfg['code_bindings'].items():assert sha256(p)==h
    assert sha256(out/'queue.jsonl')==cfg['queue_sha256'] and sha256(cfg['plan'])==cfg['plan_sha256']
    rows=read_jsonl(out/'queue.jsonl');done=[];pending=[];api=FreshApi(env,out)
    for r in rows:
        p=out/'items'/r['id']/'annotation.json'
        if p.exists():done.append(read(p))
        else:pending.append(r)
    def status(state,error=None):core.atom(out/'labels_status.json',dict(status=state,updated=core.now(),total=len(rows),completed=len(done),outcomes=Counter(x['status'] for x in done),host=socket.gethostname(),pid=__import__('os').getpid(),error=error))
    with core.exclusive(out):
        status('running')
        try:
            with ThreadPoolExecutor(max_workers=4) as pool:
                fs=[pool.submit(repair.annotate,api,r) for r in pending]
                for f in as_completed(fs):done.append(f.result());status('running')
        except Exception:api.stop.set();status('failed',traceback.format_exc());raise
        status('complete')


def main():
    p=argparse.ArgumentParser(description=__doc__);s=p.add_subparsers(dest='command',required=True)
    x=s.add_parser('prepare')
    for n in ('plan','queue','out'):x.add_argument('--'+n,required=True)
    x=s.add_parser('run');x.add_argument('--out',required=True)
    a=p.parse_args();prepare(a) if a.command=='prepare' else run(Path(a.out).resolve())


if __name__=='__main__':main()
