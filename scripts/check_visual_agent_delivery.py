#!/usr/bin/env python
"""Read-only experiment audit plus real browser acceptance for selective Agent v1.

Usage: python scripts/check_visual_agent_delivery.py [--preflight] [--url URL].
Reads launch, immutable raw/checkpoints and final unittest log; writes task-local
acceptance only after all declared stages finish. Never generates model answers.
"""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from mirrorframe.io import read_jsonl,sha256,write_json
from mirrorframe.visual_agent_data import ART,protocol
from mirrorframe.visual_agent_report import audit_run,metrics,stage_directory,pipeline_costs
from mirrorframe.paired_report import transitions
from mirrorframe.overlay_report import pair_transition
from mirrorframe.visual_agent_training import verify
from check_visual_sft_delivery import unittest_result,source_identity,BROWSER_LIB


def browser(url):
    from playwright.sync_api import sync_playwright
    errors=[];counts={}
    with sync_playwright() as pw:
        b=pw.chromium.launch(headless=True,args=['--no-sandbox','--disable-gpu'])
        page=b.new_page(viewport={'width':1440,'height':1000});page.on('pageerror',lambda e:errors.append(str(e)))
        response=page.goto(url,wait_until='domcontentloaded',timeout=60000)
        if response.status!=200 or page.locator('article').count()!=490:raise ValueError('page denominator')
        expected=page.locator('article').evaluate_all('(xs)=>xs.map(x=>({...x.dataset}))')
        for base in ('c0','fixed'):
            page.select_option('#base',base)
            for split in ('all','calibration','old_dev','new_eval'):
                page.select_option('#split',split)
                for change in ('all','improve','harm','same'):
                    page.select_option('#change',change)
                    for call in ('all','0','1'):
                        page.select_option('#call',call)
                        n=page.locator('article:not([hidden])').count()
                        wanted=sum((split=='all' or r['split']==split) and (change=='all' or r[base]==change) and (call=='all' or r['call']==call) for r in expected)
                        if n!=wanted:raise ValueError('page filter differs')
                        counts['/'.join((base,split,change,call))]=n
        urls=page.locator('img').evaluate_all('(xs)=>[...new Set(xs.map(x=>x.src))]')
        for start in range(0,len(urls),50):
            good=page.evaluate('''async urls=>Promise.all(urls.map(src=>new Promise(resolve=>{const im=new Image();const timer=setTimeout(()=>resolve(false),30000);im.onload=()=>{clearTimeout(timer);resolve(im.naturalWidth>0&&im.naturalHeight>0)};im.onerror=()=>{clearTimeout(timer);resolve(false)};im.src=src})))''',urls[start:start+50])
            if not all(good):raise ValueError('image decode failed')
        for name in ('split','change','call'):page.select_option('#'+name,'all')
        if not page.locator('article pre').first.inner_text():raise ValueError('missing raw panel')
        page.screenshot(path=str(ART/'acceptance.png'))
        b.close()
    if errors:raise ValueError(errors)
    return dict(cards=490,filter_checks=len(counts),filters=counts,unique_images_decoded=len(urls),page_errors=errors,url=url)


def processor_smoke(p,run):
    """Verify actual V3 pixels reach the real processor and failure sends no image."""
    from transformers import AutoProcessor
    from mirrorframe.trajectory_dialogue import masked_batch
    import hashlib
    processor=AutoProcessor.from_pretrained(p['model'],local_files_only=True)
    processor.image_processor.max_pixels=262144;processor.image_processor.size['longest_edge']=262144
    rows=read_jsonl(stage_directory(run,'smoke')/'raw.jsonl');checks=[]
    for r in rows:
        if r['mode']!='FIXED':continue
        history=r['turns'][0]['history']
        batch,mask=masked_batch(processor,history,dict(action='answer',semantic_answer='left'))
        n=batch['image_grid_thw'].shape[0];expected=2 if r['tool']['status']=='ok' else 1
        if n!=expected:raise ValueError('wrong actual image count')
        import torch
        if not torch.all(batch['labels'][0,:mask['prefix_tokens']]==-100):raise ValueError('history not masked')
        checks.append(dict(question_id=r['question_id'],tool_status=r['tool']['status'],images=n,
            pixel_tensor_sha256=hashlib.sha256(batch['pixel_values'].numpy().tobytes()).hexdigest(),
            image_grid_thw=batch['image_grid_thw'].tolist(),mask=mask))
    return checks


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--preflight',action='store_true')
    parser.add_argument('--url',default='http://127.0.0.1:8777/visual-agent-sft-v1/artifacts/visual_agent_sft_v1/results/review.html')
    args=parser.parse_args()
    os.environ['LD_LIBRARY_PATH']=BROWSER_LIB+(':'+os.environ['LD_LIBRARY_PATH'] if os.environ.get('LD_LIBRARY_PATH') else '')
    from playwright.sync_api import sync_playwright
    if args.preflight:
        with sync_playwright() as pw:
            b=pw.chromium.launch(headless=True,args=['--no-sandbox','--disable-gpu']);b.close()
        print('Existing browser dependencies available; no environment changes');return
    launch=json.loads((ART/'launch.json').read_text());run=Path(launch['output']);state=json.loads((run/'status.json').read_text())
    if state['status']!='compute_complete_acceptance_pending' or len(state['completed'])!=11 or any(r['exit_code'] for r in state['completed']):raise ValueError('pipeline incomplete')
    if (ART/'acceptance.json').exists():raise FileExistsError('preserve acceptance')
    expected_stages=['smoke','teacher','dataset','training_smoke','smoke_reload','training','evaluation_V640','evaluation_Agent','live_Agent','report','tests']
    if [r['stage'] for r in state['completed']]!=expected_stages:raise ValueError('wrong stage order')
    if launch['host']!=os.uname().nodename:raise ValueError('owning host verification required')
    p=protocol();items=read_jsonl(ART/'inputs.jsonl');eval_items=[r for r in items if r['split'] in ('calibration','old_dev','new_eval')]
    labels={r['question_id']:r for r in read_jsonl(Path(p['questions'])/'supervision.jsonl')}
    aggregate=json.loads((ART/'results/metrics.json').read_text());published=aggregate['cells'];verified={};sources={};details={};provenance=[]
    partitions={s:[r for r in eval_items if r['split']==s] for s in ('calibration','old_dev','new_eval')}
    for name,reserve in [('old_dev_original80',False),('old_dev_added20',True)]:
        partitions[name]=[r for r in eval_items if r['split']=='old_dev' and ('reserve_pairs.jsonl' in labels[r['question_id']]['label_origin'])==reserve]
    truth={s:[dict(r,semantic_answer=labels[r['question_id']]['semantic_answer'],sample_id=r['question_id']) for r in rr] for s,rr in partitions.items()}
    before=sha256(stage_directory(run,'training')/'verification.json');training=verify(stage_directory(run,'training'))
    if before!=sha256(stage_directory(run,'training')/'verification.json'):raise ValueError('verification recheck changed')
    for name in ('V640','Agent'):
        path=run/('evaluation_'+name);cfg,raw=audit_run(path,p,eval_items);sources[name]=source_identity(path);provenance.append(cfg['provenance'])
        for mode in ('C0','FIXED','DYNAMIC'):
            for split,gold in truth.items():
                ids={r['question_id'] for r in gold};m,d=metrics(gold,[r for r in raw if r['mode']==mode and r['question_id'] in ids])
                details[split,name+'/'+mode]=d
                if m!=published[split][name+'/'+mode]:raise ValueError('metrics recomputation differs')
                verified[name+'/'+mode+'/'+split]={k:m[k] for k in ('n','correct','pair_n','pair_correct')}
    for split,comparisons in aggregate['comparisons'].items():
        for name,expected in comparisons.items():
            a,b=name.split('__');got=dict(**transitions(truth[split],details[split,a],details[split,b]),pairs=pair_transition(truth[split],details[split,a],details[split,b]))
            if got!=expected:raise ValueError('comparison/bootstrap differs')
    sources['training']=source_identity(stage_directory(run,'training'))
    provenance.append(json.loads((stage_directory(run,'training')/'config.json').read_text())['provenance'])
    for field in ('packages','model_metadata_sha256','weight_files'):
        if any(v[field]!=provenance[0][field] for v in provenance[1:]):raise ValueError('environment/base mismatch '+field)
    tests=unittest_result(run/'tests.log')
    if tests['tests']<242:raise ValueError('missing new tests in final suite')
    if pipeline_costs(run)!=json.loads((ART/'results/pipeline_costs.json').read_text()):raise ValueError('pipeline cost recomputation differs')
    compact=json.loads((ART/'compact_manifest.json').read_text())
    for name,info in compact['files'].items():
        if sha256(ART/name)!=info['sha256'] or sha256(info['source'])!=info['sha256']:raise ValueError('compact raw copy differs')
    process_ids=[launch['pid']]+[r['pid'] for r in state['completed']]
    if launch.get('completed_dependencies_from'):
        parent=Path(launch['completed_dependencies_from'])
        dependency=json.loads((run/'dependency_paths.json').read_text())
        if sha256(parent/'status.json')!=dependency['parent_status_sha256']:raise ValueError('preserved parent status changed')
        parent_identity=json.loads((parent/'identity.json').read_text())
        if parent_identity['host']!=launch['host']:raise ValueError('parent owning host differs')
        process_ids.append(parent_identity['pid'])
    for pid in process_ids:
        path=Path('/proc')/str(pid)/'cmdline'
        if path.exists():
            cwd=Path('/proc')/str(pid)/'cwd'
            if str(ROOT).encode() in path.read_bytes() or (cwd.exists() and cwd.resolve()==ROOT):raise ValueError('task compute still live')
    gpu=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_memory','--format=csv,noheader'],text=True)
    # nvidia-smi reports host PIDs, while /proc here uses a different namespace.
    # An empty assigned GPU proves release without guessing a host PID identity.
    if any(line.split(',')[0].strip()==launch['gpu'] for line in gpu.splitlines()):
        raise ValueError('assigned GPU has a compute process; verify ownership before acceptance, never stop it')
    result=dict(status='passed',checked_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),host=os.uname().nodename,
        run=str(run),launch_sha256=sha256(ART/'launch.json'),training=training,integer_cells=verified,
        strict_answers=2940,unittest=tests,sources=sources,processor_smoke=processor_smoke(p,run),
        browser=browser(args.url),compute_processes_finished=True,gpu_process_snapshot=gpu,
        immutable_raw_copies=True,verifier_sha256=sha256(__file__),evidence_verified=False)
    write_json(ART/'acceptance.json',result)
    print('Acceptance passed',ART/'acceptance.json')


if __name__=='__main__':main()
