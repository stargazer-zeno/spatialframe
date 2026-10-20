"""Check the real local review page in Chromium without submitting human reviews.

Usage: python scripts/check_visual_prep_browser.py --url URL --out JSON.
Reads the generated HTML in a browser, checks all filters and image decoding,
and saves actual browser counts and a screenshot beside the JSON evidence.
"""
import argparse
import json
from pathlib import Path
from playwright.sync_api import sync_playwright
from mirrorframe.io import read_jsonl,write_json,sha256


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--url',required=True);p.add_argument('--out',required=True);a=p.parse_args()
    rows=read_jsonl('data/annotations/visual_assistance_prep_v1/pending_packet.jsonl')
    plan=json.loads(Path('data/annotations/visual_assistance_prep_v1/delivery_spotcheck_plan.json').read_text())
    n=len(rows);valid=sum(r['valid_pending_pair'] for r in rows)
    expected=dict(all=n,sampled=len(plan['groups']),valid=valid,problems=n-valid,smoke=180)
    errors=[];counts={}
    with sync_playwright() as pw:
        browser=pw.chromium.launch(headless=True,args=['--no-sandbox','--disable-gpu']);page=browser.new_page(viewport={'width':1440,'height':1000})
        page.on('pageerror',lambda e:errors.append(str(e)));page.goto(a.url,wait_until='domcontentloaded',timeout=60000)
        assert page.locator('article.candidate').count()==n
        assert page.locator('article.smoke').count()==180
        for value,count in expected.items():
            page.select_option('#filter',value);actual=page.locator('article:not([hidden])').count();assert actual==count,(value,actual,count);counts[value]=actual
        page.select_option('#filter','all');page.locator('article.candidate details.representations').first.locator('summary').first.click()
        assert page.locator('article.candidate details.representations').first.get_attribute('open') is not None
        # Decode every referenced image, including views hidden in collapsed details.
        urls=page.locator('img').evaluate_all('(xs)=>[...new Set(xs.map(x=>x.src))]')
        decoded=0
        for start in range(0,len(urls),100):
            result=page.evaluate('''async urls => await Promise.all(urls.map(src=>new Promise(resolve=>{const im=new Image();im.onload=()=>resolve({src,ok:im.naturalWidth>0});im.onerror=()=>resolve({src,ok:false});im.src=src;})))''',urls[start:start+100])
            assert all(r['ok'] for r in result),[r for r in result if not r['ok']]
            decoded+=len(result)
        page.locator('article.candidate').first.scroll_into_view_if_needed();page.screenshot(path=str(Path(a.out).with_suffix('.png')))
        assert not errors,errors
        browser.close()
    write_json(a.out,dict(status='passed',url=a.url,candidate_cards=n,smoke_cards=180,filter_counts=counts,unique_images_decoded=decoded,page_errors=errors,html_sha256=sha256('artifacts/visual_assistance_prep_v1/review.html'),human_submission_created=False,evidence_verified=False))
    print('Browser passed',counts,'images',decoded)

if __name__=='__main__':main()
