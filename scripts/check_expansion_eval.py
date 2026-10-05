"""Independently count and browser-check the completed added-dev automatic-tool contrast.

Usage: python scripts/check_expansion_eval.py results|browser.
Reads compact results and actual images; writes new verification JSON. Browser
checks are read-only. No labels, predictions or frozen protocols are modified.
"""
import argparse
import json
from pathlib import Path

from mirrorframe.io import read_jsonl, write_json, sha256
from mirrorframe.paired_diagnostic import select, parse
from mirrorframe.paired_report import unique
from mirrorframe.expansion_diagnostic import ROOT, DATA, GROUPS
from mirrorframe.expansion_report import calculate


def results():
    root=ROOT/'results'
    protocol=json.loads((ROOT/'protocol.json').read_text())
    gold=select(read_jsonl(DATA),'dev')
    predictions={g:read_jsonl(root/f'dev_{g}.jsonl') for g in GROUPS}
    tools=unique(read_jsonl(root/'tools.jsonl'))
    metrics,_=calculate(gold,predictions,tools,protocol['comparisons'])
    assert metrics==json.loads((root/'metrics.json').read_text())
    counts={}
    for g,records in predictions.items():
        p=unique(records);correct={r['sample_id']:parse(p[r['sample_id']]['raw']['text'])[0]==r['semantic_answer'] for r in gold}
        pairs={r['pair_id'] for r in gold}
        counts[g]=dict(total=sum(correct.values()),body=sum(correct[r['sample_id']] for r in gold if r['frame']=='body'),
            screen=sum(correct[r['sample_id']] for r in gold if r['frame']=='screen'),
            pairs=sum(all(correct[r['sample_id']] for r in gold if r['pair_id']==pair) for pair in pairs))
        m=metrics['groups'][g]
        assert counts[g]['total']/len(gold)==m['accuracy'] and counts[g]['pairs']/(len(gold)//2)==m['pair_accuracy']
        assert counts[g]['body']/(len(gold)//2)==m['frames']['body']['accuracy'] and counts[g]['screen']/(len(gold)//2)==m['frames']['screen']['accuracy']
    index=json.loads((root/'run_index.json').read_text())
    for name,digest in index['raw_sha256'].items():
        assert sha256(root/name)==digest
    assert sha256(root/'tools.jsonl')==index['tools_sha256']
    old=Path('artifacts/fixed_tool_v1/results')
    full_gold=select(read_jsonl('data/annotations/assisted_reviewed_v3/pairs.jsonl'),'dev')
    merged={g:read_jsonl(old/f'dev_{g}.jsonl')+predictions[g] for g in GROUPS}
    merged_metrics,_=calculate(full_gold,merged,{**unique(read_jsonl(old/'tools.jsonl')),**tools},protocol['comparisons'])
    assert merged_metrics==json.loads((root/'combined_metrics.json').read_text())
    return dict(metrics_recomputed_from_compact_only=True,combined_metrics_recomputed=True,raw_hashes_match=True,independent_counts=counts,
                source_group_bootstrap_comparisons=len(protocol['comparisons']))


def browser():
    from playwright.sync_api import sync_playwright
    url='http://127.0.0.1:8765/artifacts/expansion_eval_v1/results/review.html'
    with sync_playwright() as pw:
        browser=pw.chromium.launch(headless=True,args=['--no-sandbox'])
        page=browser.new_page(viewport=dict(width=1500,height=1000));errors=[]
        page.on('pageerror',lambda e:errors.append(str(e)))
        response=page.goto(url,wait_until='networkidle');assert response.status==200
        count=page.evaluate('''async()=>{const a=[...document.images];await Promise.all(a.map(i=>{i.loading='eager';return i.decode()}));if(a.some(i=>!i.naturalWidth))throw Error('undecoded image');return a.length}''')
        assert count==288 and page.locator('article').count()==96
        for label,n in [('body',48),('screen',48),('全部',96)]:
            page.get_by_role('button',name=label,exact=True).click();assert page.locator('article:visible').count()==n
        page.get_by_role('button',name='工具失败',exact=True).click()
        failures=page.locator('article:visible').count()
        expected=json.loads((ROOT/'results'/'metrics.json').read_text())['tools']['status_counts'].get('unavailable',0)
        assert failures==expected
        page.get_by_role('button',name='全部',exact=True).click()
        assert page.locator('input,textarea,select').count()==0 and not errors
        page.screenshot(path='artifacts/tool_views/expansion_eval_v1/review.png')
        browser.close()
    return dict(url=url,decoded_images=count,cards=96,tool_failure_cards=failures,filters_verified=True,page_errors=errors,read_only=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('mode',choices=['results','browser']);args=parser.parse_args()
    out=ROOT/(args.mode+'_verification.json')
    if out.exists():raise FileExistsError(out)
    result=globals()[args.mode]();write_json(out,result);print(json.dumps(result,indent=2))
