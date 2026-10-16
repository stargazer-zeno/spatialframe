"""Run the existing-data C0/OLD_CT/NEW_CT development contrast.

Usage: python -m mirrorframe.tool_main prepare|smoke|tools|infer|report.
Reads immutable original checkout inputs/models and writes this checkout's
versioned protocol, genuine observations, predictions, metrics and HTML review.
No labels enter the locator or model; report alone joins accepted answers.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import html
import json
import os
from pathlib import Path
import socket
import subprocess
import time

from .io import read_jsonl, write_json, sha256
from .input_variants import request, parse, render_views
from .query_repair_v3 import adapt, AutomaticLocatorV3
from .provenance import snapshot

SOURCE=Path('/root/nas/spatialframe')
OUT=Path('artifacts/tool_main_v1')
UUID='GPU-72f3be6a-e5c2-ba94-bfd8-48a7658e21f2'
SEED=20260920

def oldpath(value):
    p=Path(value)
    return p if p.is_absolute() else SOURCE/p

def load(path):return json.loads(Path(path).read_text())
def dump_rows(path,rows):
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    with Path(path).open('x') as f:
        for row in rows:f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
def source_hashes():
    return {name:sha256(Path(__file__).with_name(name)) for name in ('tool_main.py','query_repair_v3.py','query_repair_v2.py','fixed_tools.py','input_variants.py','model.py','expansion_diagnostic.py','paired_diagnostic.py','overlay_diagnostic.py')}
def gold():
    return read_jsonl(SOURCE/'data/annotations/assisted_reviewed_v3/pairs.jsonl')+read_jsonl(SOURCE/'data/annotations/assisted_reviewed_v3/reserve_pairs.jsonl')
def data():return load(OUT/'inputs.json')
def parent():return load(SOURCE/'artifacts/input_search_v1/protocol.json')
def legacy_tools():
    idx=load(SOURCE/'artifacts/input_search_v1/tools_execution.json');p=oldpath(idx['path'])/'tools.jsonl'
    if sha256(p)!=idx['tools_sha256']:raise ValueError('old tools changed')
    rows=read_jsonl(p)
    for r in rows:
        for k in ('view_path','crop_path'):r[k]=str(oldpath(r[k]))
    return {r['sample_id']:r for r in rows}
def gpu():
    raw=subprocess.check_output(['nvidia-smi','--query-gpu=uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
    rows=[s.split(',') for s in raw.strip().splitlines()]
    selected=[r for r in rows if r[0].strip()==UUID]
    if len(selected)!=1 or int(selected[0][1])>500 or int(selected[0][2])>5:raise RuntimeError('assigned GPU unavailable; no alternate card or waiter: '+raw)
    os.environ['CUDA_VISIBLE_DEVICES']=UUID
    return raw

def prepare():
    OUT.mkdir(parents=True,exist_ok=False)
    inputs=load(SOURCE/'artifacts/input_search_v1/inputs.json')
    clean={sid:{k:v for k,v in r.items() if k in ('sample_id','question','split','image','image_sha256')} for sid,r in inputs.items()}
    for r in clean.values():
        r['image']=str(oldpath(r['image']))
        if sha256(r['image'])!=r['image_sha256']:raise ValueError('image changed')
    write_json(OUT/'inputs.json',clean)
    training=sorted([r for r in read_jsonl(SOURCE/'data/annotations/assisted_reviewed_v3/pairs.jsonl') if r['split']=='train'],key=lambda r:r['sample_id'])
    audit=[dict(sample_id=r['sample_id'],question=r['question'],trace=adapt(r['question'])) for r in training]
    dump_rows(OUT/'training_queries.jsonl',audit)
    write_json(OUT/'training_summary.json',dict(total=len(audit),status=dict(Counter(r['trace']['status'] for r in audit)),warnings=dict(Counter(w for r in audit for w in r['trace']['warnings'])),reasons=dict(Counter(w for r in audit for w in r['trace']['reasons']))))
    p=parent(); old=legacy_tools(); reused=[]
    check_resources(p)
    # Verify model metadata/dependencies once, preserving historical metadata and paths.
    import importlib.metadata
    for name,version in p['packages'].items():
        if version is not None and importlib.metadata.version(name)!=version:raise ValueError('dependency changed '+name)
    for item in p['weight_files']:
        s=(Path(p['model'])/item['name']).stat()
        if s.st_size!=item['bytes'] or s.st_mtime_ns!=item['mtime_ns']:raise ValueError('model weight metadata changed')
    for name,digest in p['adapter_sha256'].items():
        if sha256(oldpath(p['training_run'])/name)!=digest:raise ValueError('adapter changed')
    if load(Path(p['model'])/'.spatialframe-download.json')!=p['model_download']:raise ValueError('model manifest changed')
    for split in ('calibration','dev'):
        idx=load(SOURCE/f'artifacts/input_search_v1/{split}_execution.json');run=oldpath(idx['path']);conf=load(run/'config.json')
        if idx['status']!='complete' or sha256(run/'config.json')!=idx['config_sha256']:raise ValueError('historical inference not verified')
        if conf['protocol_sha256']!=sha256(SOURCE/'artifacts/input_search_v1/protocol.json'):raise ValueError('historical protocol mismatch')
        for name in ('model.py','input_variants.py','expansion_diagnostic.py','paired_diagnostic.py','overlay_diagnostic.py'):
            if sha256(Path(__file__).with_name(name))!=p['source_sha256'][name]:raise ValueError('reused implementation changed '+name)
        ids={sid for sid,r in clean.items() if (r['split']=='calibration')==(split=='calibration')}
        for group,outgroup in [('C0','C0'),('CT','OLD_CT')]:
            expected_raw=load(SOURCE/'artifacts/input_search_v1/artifact_manifest.json')['artifact_sha256'][f'artifacts/input_search_v1/{split}_results/{group}.jsonl']
            if sha256(run/(group+'.jsonl'))!=expected_raw:raise ValueError('historical audited raw changed')
            rows=read_jsonl(run/(group+'.jsonl'))
            if len(rows)!=len(ids) or {r['sample_id'] for r in rows}!=ids:raise ValueError('baseline coverage mismatch')
            for r in rows:
                item=clean[r['sample_id']];payload=request(item,group,old[r['sample_id']])
                if sha256(payload['image'])!=r['image_sha256'] or hashlib.sha256(payload['prompt'].encode()).hexdigest()!=r['prompt_sha256']:raise ValueError('baseline input mismatch')
                if parse(r['raw']['text'],group)!=(r['semantic_answer'],r['reason']):raise ValueError('baseline parse mismatch')
                r.update(condition=outgroup,reused_from=str(run/(group+'.jsonl')),reused_sha256=sha256(run/(group+'.jsonl')))
            dump_rows(OUT/f'{split}_{outgroup}.jsonl',rows)
            reused.append(dict(split=split,condition=outgroup,path=str(run/(group+'.jsonl')),sha256=sha256(run/(group+'.jsonl')),records=len(rows)))
    write_json(OUT/'reuse.json',reused)
    write_json(OUT/'protocol.json',dict(name='tool_main_v1',created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),host=socket.gethostname(),source_checkout=str(Path.cwd()),source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),source_sha256=source_hashes(),inputs_sha256=sha256(OUT/'inputs.json'),parent_protocol_sha256=sha256(SOURCE/'artifacts/input_search_v1/protocol.json'),model=p['model'],training_run=str(oldpath(p['training_run'])),adapter_sha256=p['adapter_sha256'],grounding=p['tool_parent']['grounding_path'],pose=p['tool_parent']['pose_manifest']['path'],seed=SEED,max_pixels=262144,max_new_tokens=256,do_sample=False,groups=['C0','OLD_CT','NEW_CT'],gpu_uuid=UUID,calibration_pairs=53,dev_old_pairs=80,dev_new_pairs=20,bootstrap=2000,scope='Historically exposed same-corpus development; no independent final; no dev-driven adjustment.',evidence_verified=False,resource_mapping='relative legacy paths resolve against '+str(SOURCE),tool_pair_cache='Same image SHA256 and identical parsed query trace reused across frames; actual CPU calls counted once, per-question replay cost also reported',authorization='2026-10-16 user explicitly authorizes old data, no new downloads/manual review prerequisite, two independent tasks'))
    print('PREPARED',len(clean),flush=True)

def check_resources(p):
    from .expansion_diagnostic import versions
    if versions()!=p['tool_parent']['packages']:raise ValueError('tool dependencies changed')
    for path,expected in p['tool_parent']['tool_weight_stats'].items():
        st=Path(path).stat()
        if dict(bytes=st.st_size,mtime_ns=st.st_mtime_ns)!=expected:raise ValueError('tool weight metadata changed')
    for split in ('calibration','dev'):
        idx=load(SOURCE/f'artifacts/input_search_v1/{split}_execution.json')
        for group in ('C0','CT'):
            expected=load(SOURCE/'artifacts/input_search_v1/artifact_manifest.json')['artifact_sha256'][f'artifacts/input_search_v1/{split}_results/{group}.jsonl']
            if sha256(oldpath(idx['path'])/(group+'.jsonl'))!=expected:raise ValueError('audited historical raw changed')

def verify():
    p=load(OUT/'protocol.json')
    if p['source_sha256']!=source_hashes() or p['inputs_sha256']!=sha256(OUT/'inputs.json'):raise ValueError('frozen implementation/input changed')
    return p

def policy():
    p=verify();before=gpu()
    import torch
    from .model import HFPolicy
    torch.set_num_threads(4);torch.manual_seed(SEED)
    return HFPolicy(p['model'],max_pixels=262144,max_new_tokens=256,adapter=str(Path(p['training_run'])/'adapter')),before

def tool_one(locator,item,output):
    from PIL import Image
    with Image.open(item['image']) as im:r=locator(im.convert('RGB'),item['question'])
    r.update(sample_id=item['sample_id'],image_sha256=item['image_sha256'])
    if r['status']=='ok':
        output.mkdir(parents=True,exist_ok=True);overlay=output/(item['sample_id']+'.png');crop=output/(item['sample_id']+'_crop.png')
        meta=render_views(item['image'],r['observations'],overlay,crop)
        r.update(view_path=str(overlay.resolve()),view_sha256=sha256(overlay),crop_path=str(crop.resolve()),crop_sha256=sha256(crop),crop_metadata=meta)
    else:r.update(view_path=item['image'],view_sha256=item['image_sha256'],crop_path=item['image'],crop_sha256=item['image_sha256'],crop_metadata=None)
    return r

def smoke():
    p=verify();locator=AutomaticLocatorV3(p['grounding'],p['pose'])
    train=sorted([r for r in read_jsonl(SOURCE/'data/annotations/assisted_reviewed_v3/pairs.jsonl') if r['split']=='train'],key=lambda r:r['sample_id'])
    selected=[]
    for row in train:
        if adapt(row['question'])['status']=='ok' and row['frame']=='body':selected.append(row)
        if len(selected)==2:break
    items=[]
    for row in selected:
        im=SOURCE/'data/mirrorqa_dedup_v1/images'/row['image'];items.append(dict(sample_id=row['sample_id'],question=row['question'],image=str(im),image_sha256=sha256(im)))
    records=[tool_one(locator,item,OUT/'smoke_views') for item in items]
    del locator
    model,before=policy()
    for item,row in zip(items,records):
        payload=request(item,'CT',row);raw=model.generate([payload['image']],payload['prompt']);row['smoke_raw']=raw;row['parsed']=parse(raw['text'],'CT')
    fallback=request(items[0],'CT',dict(status='unavailable',observations={}))
    if fallback!=request(items[0],'C0'):raise AssertionError('fallback differs')
    failures=[r['parsed'][1] for r in records if r['parsed'][1] is not None]
    write_json(OUT/'smoke.json',dict(gpu_before=before,records=records,status='failed' if failures else 'complete',fallback_exact=True))
    if failures:raise ValueError('smoke format failure '+repr(failures))
    print('SMOKE COMPLETE',flush=True)

def compute_tools():
    p=verify();items=data();tag=time.strftime('%Y%m%dT%H%M%SZ',time.gmtime())+'_'+socket.gethostname()+'_tool_main_tools'
    run=Path('artifacts/runs')/tag;run.mkdir(parents=True,exist_ok=False)
    write_json(OUT/'tools_execution.json',dict(status='running',path=str(run.resolve()),pid=os.getpid(),host=socket.gethostname()))
    write_json(run/'config.json',dict(protocol_sha256=sha256(OUT/'protocol.json'),provenance=snapshot(run,p['model'])))
    locator=AutomaticLocatorV3(p['grounding'],p['pose']);cache={};rows=[]
    with (run/'tools.jsonl').open('x') as stream:
        for sid,item in sorted(items.items()):
            trace=adapt(item['question']);key=(item['image_sha256'],json.dumps(trace,ensure_ascii=False,sort_keys=True))
            if key in cache:
                r=dict(cache[key],sample_id=sid,reused_within_run=cache[key]['sample_id'],actual_seconds=0,actual_calls=0)
            else:
                r=tool_one(locator,item,run/'views');r.update(reused_within_run=None,actual_seconds=r['elapsed_seconds'],actual_calls=r['tool_calls']);cache[key]=r
            stream.write(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n');stream.flush();rows.append(r)
            write_json(run/'status.json',dict(status='running',records=len(rows),unique_queries=len(cache)))
            print('TOOL',len(rows),r['status'],r['reused_within_run'],flush=True)
    dump_rows(OUT/'tools.jsonl',rows)
    write_json(run/'status.json',dict(status='complete',records=len(rows),unique_queries=len(cache)))
    write_json(OUT/'tools_execution.json',dict(status='complete',path=str(run.resolve()),records=len(rows),unique_queries=len(cache),sha256=sha256(OUT/'tools.jsonl')))

def infer():
    p=verify();items=data();tools={r['sample_id']:r for r in read_jsonl(OUT/'tools.jsonl')}
    if set(tools)!=set(items) or load(OUT/'tools_execution.json')['status']!='complete':raise ValueError('tool coverage')
    if sha256(OUT/'tools.jsonl')!=load(OUT/'tools_execution.json')['sha256']:raise ValueError('tool raw changed')
    for sid,item in items.items():
        if sha256(item['image'])!=item['image_sha256']:raise ValueError('original image changed')
        if sha256(tools[sid]['view_path'])!=tools[sid]['view_sha256']:raise ValueError('tool image changed')
    model,before=policy();tag=time.strftime('%Y%m%dT%H%M%SZ',time.gmtime())+'_'+socket.gethostname()+'_tool_main_infer'
    run=Path('artifacts/runs')/tag;run.mkdir(parents=True,exist_ok=False)
    write_json(run/'config.json',dict(gpu_before=before,protocol_sha256=sha256(OUT/'protocol.json'),source_sha256=source_hashes(),host=socket.gethostname(),pid=os.getpid(),provenance=snapshot(run,p['model'])))
    write_json(OUT/'inference_execution.json',dict(status='running',path=str(run.resolve()),host=socket.gethostname(),pid=os.getpid()))
    for split in ('calibration','dev'):
        subset=[r for r in items.values() if (r['split']=='calibration')==(split=='calibration')]
        with (OUT/f'{split}_NEW_CT.jsonl').open('x') as f:
            for i,item in enumerate(sorted(subset,key=lambda r:r['sample_id'])):
                payload=request(item,'CT',tools[item['sample_id']]);raw=model.generate([payload['image']],payload['prompt']);answer,reason=parse(raw['text'],'CT')
                record=dict(sample_id=item['sample_id'],split=item['split'],group='CT',condition='NEW_CT',image_path=payload['image'],image_sha256=sha256(payload['image']),prompt_sha256=hashlib.sha256(payload['prompt'].encode()).hexdigest(),raw=raw,semantic_answer=answer,reason=reason)
                f.write(json.dumps(record,ensure_ascii=False,allow_nan=False)+'\n');f.flush()
                write_json(run/'status.json',dict(status='running',split=split,records=i+1))
                print('INFER',split,i+1,flush=True)
    write_json(run/'status.json',dict(status='complete',records=306));write_json(OUT/'inference_execution.json',dict(status='complete',path=str(run.resolve()),records=306))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=['prepare','smoke','tools','infer','report']);args=parser.parse_args()
    try:
        if args.action=='tools':compute_tools()
        elif args.action=='report':
            from .tool_main_report import report
            report()
        else:globals()[args.action]()
    except Exception as exc:
        index=OUT/({'tools':'tools','infer':'inference'}.get(args.action,args.action)+'_execution.json')
        status=load(index) if index.exists() else {}
        status.update(status='failed',error=repr(exc),host=socket.gethostname(),pid=os.getpid())
        if status.get('path'):write_json(Path(status['path'])/'status.json',status)
        if OUT.exists():write_json(index,status)
        raise
