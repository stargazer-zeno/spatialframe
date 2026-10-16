#!/usr/bin/env python
"""Check the integrated matched-experiment and old-diagnosis pages in Chromium.

Usage: python scripts/check_identity_match_review.py --url http://127.0.0.1:PORT
--out NEW_JSON. Reads served artifacts and recorded metrics; checks real images,
filters and raw expansion, then writes browser evidence and an entry screenshot.
"""
import argparse
import json
from pathlib import Path
from playwright.sync_api import sync_playwright


def check(url, out):
    if out.exists():
        raise FileExistsError(out)
    matched = json.loads(Path('artifacts/identity_match_v1/results/metrics.json').read_text())
    cases = json.loads(Path('artifacts/identity_diagnosis_v1/cases.json').read_text())
    errors = []
    result = dict(status='passed',base_url=url,client_ssh_forwarding_verified=False)
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True,args=['--no-sandbox','--disable-gpu'])
        page = browser.new_page(viewport={'width':1440,'height':1000})
        page.on('pageerror',lambda error: errors.append(str(error)))
        response = page.goto(url+'/identity_match_integration_v1/index.html',wait_until='domcontentloaded')
        assert response.status == 200
        links = page.locator('a[data-review]').evaluate_all('(xs)=>xs.map(x=>x.href)')
        assert len(links) == 2
        page.screenshot(path=str(out.with_suffix('.png')))
        for name, link, count in zip(('matched','diagnosis'),links,(306,200)):
            response = page.goto(link,wait_until='domcontentloaded')
            assert response.status == 200 and page.locator('article').count() == count
            page.eval_on_selector_all('img',"xs=>xs.forEach(x=>x.loading='eager')")
            page.wait_for_function('Array.from(document.images).every(x=>x.complete&&x.naturalWidth>0)',timeout=60000)
            assert page.locator('img').count() == count
            filters = {}
            if name == 'matched':
                for relation in ('all','same','opposite'):
                    page.select_option('#relation',relation)
                    suffix = '' if relation == 'all' else '_'+relation
                    expected_n = sum(matched['groups'][s+suffix]['M_ID']['n'] for s in ('calibration','dev'))
                    expected_fix = sum(matched['comparisons'][s+suffix]['M_REP__M_ID']['wrong_to_right'] for s in ('calibration','dev'))
                    expected_harm = sum(matched['comparisons'][s+suffix]['M_REP__M_ID']['right_to_wrong'] for s in ('calibration','dev'))
                    for label, expected in [('全部',expected_n),('改善',expected_fix),('退化',expected_harm),('不变',expected_n-expected_fix-expected_harm)]:
                        page.get_by_role('button',name=label,exact=True).click()
                        actual = page.locator('article:visible').count()
                        assert actual == expected, (relation,label,actual,expected)
                        filters[relation+'/'+label] = actual
                page.select_option('#relation','all')
                page.get_by_role('button',name='全部',exact=True).click()
            else:
                for value in ('all','i_g_changed','common_failure','same','opposite','body','screen','dev_old','dev_new'):
                    expected = sum(value == 'all' or
                        (value in ('i_g_changed','common_failure') and c[value]) or
                        value in (c['relation'],c['frame'],c['cohort']) for c in cases)
                    page.select_option('#filter',value)
                    actual = page.locator('article:visible').count()
                    assert actual == expected, (value,actual,expected)
                    filters[value] = actual
                page.select_option('#filter','all')
            assert page.locator('article:visible').count() == count
            page.locator('summary').first.click()
            assert page.locator('details[open]').count() == 1
            result[name] = dict(url=link,cards=count,decoded_images=count,filter_counts=filters)
        browser.close()
    assert not errors
    result['page_errors'] = errors
    with out.open('x') as stream:
        json.dump(result,stream,ensure_ascii=False,indent=2);stream.write('\n')
    print(json.dumps(result,ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url',required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args();check(args.url.rstrip('/'),args.out)
