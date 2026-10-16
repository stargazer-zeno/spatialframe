#!/usr/bin/env python
"""Check the integrated static review entry and both experiment pages in Chromium.

Usage: python scripts/check_parallel_review.py --url http://127.0.0.1:8772
--out NEW_JSON. Reads served pages and metrics; writes browser evidence and a PNG
beside NEW_JSON. Does not change experiment raw, labels or prior browser records.
"""
import argparse
import json
from pathlib import Path
from playwright.sync_api import sync_playwright


def check(url, out):
    if out.exists():
        raise FileExistsError(out)
    tool = json.loads(Path('artifacts/tool_main_v1/metrics.json').read_text())
    identity = json.loads(Path('artifacts/identity_ablation_v1/results/metrics.json').read_text())
    errors = []
    result = dict(status='passed', base_url=url, client_ssh_forwarding_verified=False)
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True, args=['--no-sandbox', '--disable-gpu'])
        page = browser.new_page(viewport={'width':1440, 'height':1000})
        page.on('pageerror', lambda error: errors.append(str(error)))
        page.goto(url+'/parallel_main_v1/index.html', wait_until='domcontentloaded')
        links = page.locator('a[data-review]').evaluate_all('(xs)=>xs.map(x=>x.href)')
        assert len(links) == 2
        page.screenshot(path=str(out.with_suffix('.png')))
        for name, link in zip(('tool','identity'), links):
            response=page.goto(link,wait_until='domcontentloaded')
            assert response.status == 200
            assert page.locator('article').count() == 306
            page.eval_on_selector_all('img', "xs=>xs.forEach(x=>x.loading='eager')")
            page.wait_for_function('Array.from(document.images).every(x=>x.complete&&x.naturalWidth>0)',timeout=120000)
            n=page.locator('img').count();assert n==(918 if name=='tool' else 306)
            counts={}
            if name=='tool':
                for value,key in [('improved','wrong_to_right'),('worsened','right_to_wrong')]:
                    page.select_option('#change',value);count=page.locator('article:visible').count()
                    assert count==sum(tool[s]['comparisons']['C0_to_NEW_CT']['transitions'][key] for s in ('calibration','dev'))
                    counts[value]=count
                page.select_option('#change','all');page.select_option('#split','dev_new')
                assert page.locator('article:visible').count()==40
                page.select_option('#split','all')
            else:
                for value,label,key in [('improved','改善','wrong_to_right'),('worsened','退化','right_to_wrong')]:
                    page.get_by_role('button',name=label,exact=True).click();count=page.locator('article:visible').count()
                    assert count==sum(identity['comparisons'][s]['G__I'][key] for s in ('calibration','dev'))
                    counts[value]=count
                page.get_by_role('button',name='不变',exact=True).click()
                assert page.locator('article:visible').count()==306-sum(counts.values())
                page.get_by_role('button',name='全部',exact=True).click()
                page.locator('summary').first.click();assert page.locator('details[open]').count()==1
            assert page.locator('article:visible').count()==306
            result[name]=dict(url=link,cards=306,decoded_images=n,filter_counts=counts)
        browser.close()
    assert not errors
    result['page_errors']=errors
    with out.open('x') as stream:
        json.dump(result,stream,ensure_ascii=False,indent=2);stream.write('\n')
    print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url',required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();check(args.url.rstrip('/'),args.out)
