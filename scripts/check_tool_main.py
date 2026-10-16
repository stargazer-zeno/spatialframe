"""Independently audit tool-main raw counts and optionally the local review page.

Usage: python scripts/check_tool_main.py [--browser-url http://127.0.0.1:8770/].
Inputs protocol/accepted labels/raw/metrics; output independent_audit.json and,
when requested, browser.json/review.png. Does not load models or change labels.
"""
import argparse
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path


def load(path):return json.loads(Path(path).read_text())
def rows(path):return [json.loads(s) for s in Path(path).read_text().splitlines()]
def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
class ObjectPairs(list):pass

def answer(text):
    try:
        pairs=json.loads(text,object_pairs_hook=ObjectPairs)
        if not isinstance(pairs,ObjectPairs):return None
        if len(pairs)!=1 or pairs[0][0]!='semantic_answer' or pairs[0][1] not in ('left','right','unknown'):return None
        return pairs[0][1]
    except (ValueError,TypeError,IndexError):return None
def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--root',default='artifacts/tool_main_v1');ap.add_argument('--source',default='/root/nas/spatialframe');ap.add_argument('--browser-url');args=ap.parse_args();root=Path(args.root);source=Path(args.source)
    accepted={r['sample_id']:r for name in ('pairs.jsonl','reserve_pairs.jsonl') for r in rows(source/'data/annotations/assisted_reviewed_v3'/name)}
    inputs=load(root/'inputs.json');metrics=load(root/'metrics.json');audit={};newraw={};c0raw={}
    for split in ('calibration','dev'):
        expected={sid for sid,r in inputs.items() if (r['split']=='calibration')==(split=='calibration')}
        raw={g:rows(root/f'{split}_{g}.jsonl') for g in ('C0','OLD_CT','NEW_CT')};newraw.update({r['sample_id']:r for r in raw['NEW_CT']});c0raw.update({r['sample_id']:r for r in raw['C0']})
        indexed={g:{r['sample_id']:r for r in rr} for g,rr in raw.items()}
        for g,rr in raw.items():
            assert len(rr)==len(expected) and set(indexed[g])==expected
            for r in rr:
                assert answer(r['raw']['text'])==r['semantic_answer'];assert (r['reason'] is None)==(answer(r['raw']['text']) is not None)
        for subset in ([split] if split=='calibration' else ['dev','dev_old','dev_new']):
            ids=[sid for sid in expected if subset in ('calibration','dev') or inputs[sid]['split']==subset];got={}
            for g in raw:
                n=Counter();pairs=defaultdict(list)
                for sid in ids:
                    r=accepted[sid];ok=answer(indexed[g][sid]['raw']['text'])==r['semantic_answer'];n['all']+=ok;n[r['frame']]+=ok;n[r['frame']+'_'+r['semantic_answer']]+=ok;pairs[r['source_group']].append(ok)
                pair_correct=sum(len(v)==2 and all(v) for v in pairs.values());assert all(len(v)==2 for v in pairs.values());assert pair_correct==metrics[subset]['metrics'][g]['pair_correct']
                for key,v in n.items():assert v==metrics[subset]['metrics'][g]['correct'][key]
                got[g]=dict(correct=dict(n),pair_correct=pair_correct)
            for a,b in [('C0','OLD_CT'),('C0','NEW_CT'),('OLD_CT','NEW_CT')]:
                transition=Counter()
                for sid in ids:
                    ac=indexed[a][sid]['semantic_answer']==accepted[sid]['semantic_answer'];bc=indexed[b][sid]['semantic_answer']==accepted[sid]['semantic_answer'];transition[('right' if ac else 'wrong')+'_to_'+('right' if bc else 'wrong')]+=1
                assert dict(transition)==metrics[subset]['comparisons'][a+'_to_'+b]['transitions']
            audit[subset]=got
    tools=rows(root/'tools.jsonl');assert len(tools)==306 and {r['sample_id'] for r in tools}==set(inputs)
    fallback=0;fallback_text_differences=[]
    for r in tools:
        assert digest(r['view_path'])==r['view_sha256']
        if r['status']!='ok':
            assert r['observations']=={} and r['view_sha256']==inputs[r['sample_id']]['image_sha256'];fallback+=1
            sid=r['sample_id'];assert newraw[sid]['prompt_sha256']==c0raw[sid]['prompt_sha256']
            if newraw[sid]['raw']['text']!=c0raw[sid]['raw']['text']:fallback_text_differences.append(sid)
        if r['query_trace']['status']=='unavailable':assert r['tool_calls']==0 and r['query_trace']['queries'] is None
    for entry in ('tools_execution.json','inference_execution.json'):
        execution=load(root/entry);assert execution['status']=='complete';run=Path(execution['path']);config=load(run/'config.json')
        assert config['protocol_sha256']==digest(root/'protocol.json')
        for name,sha in config['provenance']['source_sha256'].items():assert digest(run/'source_snapshot'/name)==sha
    query_rows=rows(root/'training_queries.jsonl');summary=load(root/'query_change_summary.json')
    assert len(query_rows)==summary['total']==640
    assert sum(r['trace']['status']=='ok' for r in query_rows)==summary['counts']['v3_ok']
    keys=('owner_query','target_query','direction','anchor_family')
    changed=sum(any(r['trace']['original'].get(k)!=r['trace']['queries'][k] for k in keys) for r in query_rows if r['trace']['status']=='ok')
    assert changed==summary['counts']['executable_query_changed']
    assert digest(source/'artifacts/query_repair_v2/first_pass.json')==summary['existing_review']['sha256']
    result=dict(status='passed',independent_integer_counts=audit,raw_records=918,tools=306,unavailable=fallback,fallback_text_differences=fallback_text_differences,source_snapshots_verified=True,evidence_verified=False)
    (root/'independent_audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    if args.browser_url:
        from playwright.sync_api import sync_playwright
        with sync_playwright() as pw:
            browser=pw.chromium.launch(headless=True,args=['--no-sandbox','--disable-gpu']);page=browser.new_page(viewport={'width':1440,'height':1000});errors=[];page.on('pageerror',lambda e:errors.append(str(e)));page.goto(args.browser_url,wait_until='domcontentloaded');assert page.locator('article').count()==306
            page.eval_on_selector_all('img',"xs=>xs.forEach(x=>x.loading='eager')");page.wait_for_function("Array.from(document.images).every(x=>x.complete&&x.naturalWidth>0)",timeout=120000)
            page.select_option('#change','improved');improved=page.locator('article:visible').count();want=sum(metrics[s]['comparisons']['C0_to_NEW_CT']['transitions'].get('wrong_to_right',0) for s in ('calibration','dev'));assert improved==want
            page.select_option('#change','worsened');worsened=page.locator('article:visible').count();want=sum(metrics[s]['comparisons']['C0_to_NEW_CT']['transitions'].get('right_to_wrong',0) for s in ('calibration','dev'));assert worsened==want
            page.select_option('#change','all');page.select_option('#split','dev_new');assert page.locator('article:visible').count()==40
            page.select_option('#split','all');page.screenshot(path=str(root/'review.png'));assert not errors
            (root/'browser.json').write_text(json.dumps(dict(status='passed',url=args.browser_url,cards=306,decoded_images=page.locator('img').count(),improved=improved,worsened=worsened,page_errors=errors,client_ssh_forwarding_verified=False),indent=2)+'\n');browser.close()
    print('Independent audit passed')

if __name__=='__main__':main()
