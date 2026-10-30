#!/usr/bin/env python
"""Independently recount completed formal raw and verify the real review page.

Usage: python scripts/audit_pipeline_formal.py [--browser]. Reads frozen formal
raw/reports; writes bound audit JSON, matched warm timings and optional browser
checks. Uses no model/GPU and never rewrites the experiment's raw or protocol.
"""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import random
import socket
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from mirrorframe.io import sha256,read_jsonl,write_json
from mirrorframe.pipeline_resources import ART,read_protocol
from mirrorframe.reward_pilot import FORMAL,PILOT


def side(text):
    def object_pairs(pairs):
        if len(pairs)!=len(dict(pairs)):raise ValueError('duplicate JSON key')
        return dict(pairs)
    try:
        v=json.loads(text,object_pairs_hook=object_pairs)
        if isinstance(v,dict) and set(v)=={'action','semantic_answer'} and v['action']=='answer' and v['semantic_answer'] in ('left','right','unknown'):return v['semantic_answer']
    except (ValueError,TypeError):pass
    return None


def interval(values):
    rng=random.Random(20260920);samples=[]
    for _ in range(2000):
        draw=[values[rng.randrange(len(values))] for _ in values]
        samples.append(sum(sum(v) for v in draw)/sum(map(len,draw)))
    samples.sort();return [samples[50],samples[1950]]


def audit():
    p=read_protocol();out=ART/'results';m=json.loads((out/'metrics.json').read_text())
    labels={r['question_id']:r for r in read_jsonl(p['labels'])}
    allitems=[r for r in read_jsonl(ART/'inputs.jsonl') if r['split'] in ('calibration','old_dev','new_eval')]
    sources=json.loads((out/'source_manifest.json').read_text());cells={}
    for key in ('Agent','V640','RL','SFT','Agent_historical_fixed_dynamic'):
        source=sources[key];path=Path(source['path'])/'raw.jsonl'
        if sha256(path)!=source['raw_sha256']:raise ValueError('raw changed')
        for row in read_jsonl(path):
            if key=='Agent_historical_fixed_dynamic' and row['mode'] not in ('FIXED','DYNAMIC'):continue
            name=('Agent' if key=='Agent_historical_fixed_dynamic' else key)+'/'+row['mode']
            qid=row['question_id'];parsed=side(row['turns'][-1]['raw']['text'])
            if parsed!=row['semantic_answer']:raise ValueError('independent parse mismatch')
            if qid in cells.setdefault(name,{}):raise ValueError('duplicate result')
            cells[name][qid]=row
    ncell=ncomp=0;counts={}
    for split,expected in m['cells'].items():
        items=[r for r in allitems if r['split']==split] if not split.startswith('old_dev_') else [r for r in allitems if r['split']=='old_dev' and ('reserve_pairs.jsonl' in labels[r['question_id']]['label_origin'])==(split=='old_dev_added20')]
        bits={};pairbits={}
        for key,index in cells.items():
            bits[key]={r['question_id']:int(side(index[r['question_id']]['turns'][-1]['raw']['text'])==labels[r['question_id']]['semantic_answer']) for r in items}
            grouped=defaultdict(list)
            for r in items:grouped[r['source_group']].append(bits[key][r['question_id']])
            if any(len(v)!=2 for v in grouped.values()):raise ValueError('pair denominator')
            pairbits[key]={k:int(all(v)) for k,v in grouped.items()}
            ex=expected[key];correct=sum(bits[key].values());paircorrect=sum(pairbits[key].values())
            if (ex['correct'],ex['pair_correct'],ex['n'],ex['pair_n'])!=(correct,paircorrect,len(items),len(grouped)):raise ValueError('integer mismatch')
            if ex['accuracy_ci95']!=interval(list(grouped.values())) or ex['pair_ci95']!=interval([[v] for v in pairbits[key].values()]):raise ValueError('cell CI mismatch')
            for frame in ('body','screen'):
                ids=[r['question_id'] for r in items if r['frame']==frame]
                if ex['frames'][frame]!={'n':len(ids),'correct':sum(bits[key][q] for q in ids)}:raise ValueError('frame count mismatch')
            for answer in ('left','right'):
                ids=[r['question_id'] for r in items if r['frame']=='body' and labels[r['question_id']]['semantic_answer']==answer]
                if ex['body_recall'][answer]['n']!=len(ids) or ex['body_recall'][answer]['correct']!=sum(bits[key][q] for q in ids):raise ValueError('recall mismatch')
            rr=[index[r['question_id']] for r in items]
            if ex['tools']['requests']!=sum(r['tool_requests'] for r in rr):raise ValueError('call count mismatch')
            if ex['status_counts'].get('format_failure',0)!=sum(side(r['turns'][-1]['raw']['text']) is None for r in rr):raise ValueError('format mismatch')
            counts[split+'/'+key]=dict(correct=correct,pair_correct=paircorrect);ncell+=1
        for comparison,ex in m['comparisons'][split].items():
            a,b=comparison.split('__');grouped=defaultdict(list)
            for r in items:grouped[r['source_group']].append(bits[b][r['question_id']]-bits[a][r['question_id']])
            for x,y in [(bits[a],bits[b]),(pairbits[a],pairbits[b])]:
                target=ex if x is bits[a] else ex['pairs']
                correction=sum(not x[k] and y[k] for k in x);harm=sum(x[k] and not y[k] for k in x)
                ci=interval(list(grouped.values())) if x is bits[a] else interval([[y[k]-x[k]] for k in x])
                if (target['wrong_to_right'],target['right_to_wrong'])!=(correction,harm) or target['net_change_ci95']!=ci:raise ValueError('transition mismatch')
            ncomp+=1
    # Matched cold-start exclusion, same question IDs in both modes.
    matched={}
    import numpy as np
    for name in ('Agent','RL','SFT'):
        rr=read_jsonl(FORMAL/('live_'+name)/'raw.jsonl')
        cold={r['question_id'] for r in rr if r['tool'] and r['tool']['cold_start']}
        common={r['question_id'] for r in rr}-cold;matched[name]=dict(excluded_ids=sorted(cold),paired_questions=len(common),modes={})
        for mode in ('FIXED','DYNAMIC'):
            chosen=[r for r in rr if r['mode']==mode and r['question_id'] in common];times=[r['cost']['end_to_end_seconds'] for r in chosen]
            matched[name]['modes'][mode]=dict(n=len(chosen),sum_seconds=sum(times),mean=float(np.mean(times)),p50=float(np.percentile(times,50)),p95=float(np.percentile(times,95)))
    write_json(out/'matched_online_costs.json',matched)
    result=dict(status='passed',protocol_sha256=sha256(ART/'protocol.json'),labels_sha256=sha256(p['labels']),metrics_sha256=sha256(out/'metrics.json'),costs_sha256=sha256(out/'costs.json'),source_manifest_sha256=sha256(out/'source_manifest.json'),main_units=4410,v640_anchor=490,cells_verified=ncell,comparisons_verified=ncomp,integer_counts=counts)
    write_json(ART/'independent_audit.json',result)
    return dict(cells=ncell,comparisons=ncomp)


def browser():
    os.environ['LD_LIBRARY_PATH']='/root/.cache/spatialframe-browser-deps/root/usr/lib/x86_64-linux-gnu'+(':'+os.environ['LD_LIBRARY_PATH'] if os.environ.get('LD_LIBRARY_PATH') else '')
    from playwright.sync_api import sync_playwright
    sock=socket.socket();sock.bind(('127.0.0.1',0));port=sock.getsockname()[1];sock.close()
    server=subprocess.Popen([sys.executable,'-m','http.server',str(port),'--bind','127.0.0.1','--directory','/root/nas/spatialframe_tasks'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    try:
        time.sleep(.5);url=f'http://127.0.0.1:{port}/visual-agent-rl-v1/artifacts/visual_agent_rl_v1/results/review.html'
        errors=[]
        with sync_playwright() as pw:
            b=pw.chromium.launch(headless=True,args=['--no-sandbox','--disable-gpu']);page=b.new_page();page.on('pageerror',lambda e:errors.append(str(e)))
            if page.goto(url,wait_until='domcontentloaded').status!=200:raise ValueError('page HTTP failure')
            if page.locator('article').count()!=490:raise ValueError('card denominator')
            expected=page.locator('article').evaluate_all('(xs)=>xs.map(x=>({...x.dataset}))')
            for split in ('all','calibration','old_dev','new_eval'):
                for change in ('all','improve','harm','same'):
                    page.select_option('#split',split);page.select_option('#change',change)
                    n=sum((split=='all' or r['split']==split) and (change=='all' or r['change']==change) for r in expected)
                    if page.locator('article:not([hidden])').count()!=n:raise ValueError('filter failure')
            urls=page.locator('img').evaluate_all('(xs)=>[...new Set(xs.map(x=>x.src))]')
            for start in range(0,len(urls),40):
                okay=page.evaluate('''async urls=>Promise.all(urls.map(src=>new Promise(resolve=>{let im=new Image();let timer=setTimeout(()=>resolve(false),30000);im.onload=()=>{clearTimeout(timer);resolve(im.naturalWidth>0)};im.onerror=()=>{clearTimeout(timer);resolve(false)};im.src=src})))''',urls[start:start+40])
                if not all(okay):raise ValueError('image decode')
            if page.locator('article pre').count()!=490 or not page.locator('article pre').first.inner_text():raise ValueError('raw panel')
            page.select_option('#split','all');page.select_option('#change','all');page.screenshot(path=str(ART/'formal_review.png'));b.close()
        if errors:raise ValueError(errors)
        result=dict(status='passed',review_sha256=sha256(ART/'results/review.html'),cards=490,images_decoded=len(urls),page_errors=errors,filters_and_raw_verified=True,url=url,server_stopped_after_audit=True)
        write_json(ART/'browser_verification.json',result);return result
    finally:server.terminate();server.wait(timeout=10)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--browser',action='store_true');args=ap.parse_args()
    print(json.dumps(audit()),flush=True)
    if args.browser:print(json.dumps(browser()),flush=True)
