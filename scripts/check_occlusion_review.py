#!/usr/bin/env python
"""Validate actual occlusion review images, filters and raw expansion in Chromium.

Usage: python scripts/check_occlusion_review.py --url URL --out NEW_JSON.
Reads frozen records and real predictions; emits browser evidence and screenshot.
"""
import argparse
import json
from pathlib import Path
from playwright.sync_api import sync_playwright


def rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def check(url,out):
    if out.exists():raise FileExistsError(out)
    base=Path('artifacts/occlusion_v1');inputs=rows(base/'eval_inputs.jsonl')
    gold={r['sample_id']:r for f in ('pairs.jsonl','reserve_pairs.jsonl') for r in rows(Path('data/annotations/assisted_reviewed_v3')/f)}
    preds={g:{r['sample_id']:r for r in rows(base/'results'/f'predictions_{g}.jsonl')} for g in ('TARGET','BACKGROUND')}
    expected=[]
    for r in inputs:
        sid=r['sample_id']; truth=gold[sid];change='unavailable'
        if r['status']=='available':
            a=preds['TARGET'][sid]['semantic_answer']==truth['semantic_answer'];b=preds['BACKGROUND'][sid]['semantic_answer']==truth['semantic_answer']
            change='target_harm' if b and not a else 'background_harm' if a and not b else 'same'
        expected.append(dict(split=r['split'],frame=truth['frame'],change=change))
    errors=[];counts={}
    with sync_playwright() as p:
        browser=p.chromium.launch(headless=True,args=['--no-sandbox','--disable-gpu'])
        page=browser.new_page(viewport={'width':1440,'height':1000});page.on('pageerror',lambda e:errors.append(str(e)))
        assert page.goto(url,wait_until='domcontentloaded').status==200
        assert page.locator('article').count()==306
        page.wait_for_function('Array.from(document.images).every(x=>x.complete&&x.naturalWidth>0)',timeout=60000)
        images=306+2*sum(r['status']=='available' for r in inputs)
        assert page.locator('img').count()==images
        for split in ('all','calibration','dev_old','dev_new'):
            for frame in ('all','body','screen'):
                for change in ('all','target_harm','background_harm','same','unavailable'):
                    choices=dict(split=split,frame=frame,change=change)
                    for k,v in choices.items():page.select_option('#'+k,v)
                    n=sum(all(v=='all' or r[k]==v for k,v in choices.items()) for r in expected)
                    actual=page.locator('article:visible').count();assert actual==n,(choices,actual,n)
                    counts['/'.join(choices.values())]=n
        for k in ('split','frame','change'):page.select_option('#'+k,'all')
        page.locator('summary').first.click();assert page.locator('details[open]').count()==1
        page.screenshot(path=str(out.with_suffix('.png')));browser.close()
    assert not errors
    out.write_text(json.dumps(dict(status='passed',url=url,cards=306,images=images,filters=counts,page_errors=errors,client_ssh_forwarding_verified=False),ensure_ascii=False,indent=2)+'\n')
    print('Browser verified',306,images,len(counts))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--url',required=True);parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();check(args.url,args.out)
