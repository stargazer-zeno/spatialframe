"""Check real formal-question pages and discard synthetic browser receipts.

Usage: python scripts/check_visual_question_browser.py [--final].
Uses existing localhost:8776 read-only service and Chromium; verifies frozen
groups, explicit export/import, error expansion, filters and actual images.
No synthetic receipt is passed to the real acceptance importer.
"""
import argparse
import json
from pathlib import Path
import tempfile
from playwright.sync_api import sync_playwright
from mirrorframe.io import read_jsonl,write_json,sha256
from mirrorframe.visual_questions import ROOT,ART


def main(final=False):
    url='http://127.0.0.1:8776/artifacts/visual_questions_v2/'
    mapping=ART/('all_question_views.jsonl' if final else 'smoke_question_views.jsonl')
    expected=len(read_jsonl(mapping))
    if final:assert expected==1770
    errors=[]
    with tempfile.TemporaryDirectory(prefix='synthetic_visual_receipt_') as tmp, sync_playwright() as pw:
        browser=pw.chromium.launch(headless=True,args=['--no-sandbox','--disable-gpu'])
        context=browser.new_context(accept_downloads=True,viewport={'width':1440,'height':1000})
        page=context.new_page();page.on('pageerror',lambda e:errors.append(str(e)))
        page.goto(url+'review.html',wait_until='domcontentloaded')
        assert page.locator('#group option').count()==21
        assert page.evaluate('Object.keys(receipts).length')==0
        assert page.locator('#reviewer').input_value()==''
        sampled=[]
        for group in range(1,22):
            page.select_option('#group',str(group))
            page.wait_for_function('pic.complete && pic.naturalWidth>0')
            assert page.locator('#item option').count()==1
            sampled.append(page.locator('#item').input_value())
            assert page.locator('#body').input_value() and page.locator('#screen').input_value()
        plan=json.loads((ROOT/'spotcheck_plan.json').read_text())
        assert sampled==[g['sampled_id'] for g in plan['groups']]
        page.select_option('#group','1');page.wait_for_function('pic.complete && pic.naturalWidth>0')
        page.fill('#reviewer','SYNTHETIC_BROWSER_TEST_ONLY')
        page.select_option('#decision','confirmed');page.click('#save')
        assert page.evaluate('Object.keys(receipts).length')==1
        assert page.locator('#item option').count()==1
        question=page.locator('#body').input_value()
        page.fill('#body',question+'（合成浏览器测试，不提交）')
        page.select_option('#decision','corrected')
        page.fill('#notes','Synthetic browser test only; discarded, not a human review.')
        page.click('#save')
        assert page.locator('#item option').count()==20
        with page.expect_download() as download:page.click('#export')
        receipt_path=Path(tmp)/'synthetic.json';download.value.save_as(str(receipt_path))
        bundle=json.loads(receipt_path.read_text())
        assert len(bundle['receipts'])==1 and bundle['receipts'][0]['decision']=='corrected'
        assert bundle['receipts'][0]['reviewer_id']=='SYNTHETIC_BROWSER_TEST_ONLY'
        assert bundle['plan_sha256']==sha256(ROOT/'spotcheck_plan.json')
        # A fresh ephemeral browser context proves import works without prior state.
        fresh=browser.new_context(viewport={'width':1440,'height':1000})
        imported=fresh.new_page();imported.goto(url+'review.html',wait_until='domcontentloaded')
        imported.set_input_files('#import',str(receipt_path))
        imported.wait_for_function('Object.keys(receipts).length===1')
        assert imported.locator('#item option').count()==20
        imported.evaluate('localStorage.clear()');fresh.close()
        page.evaluate('localStorage.clear()')
        page.goto(url+'observations.html',wait_until='domcontentloaded',timeout=60000)
        assert page.locator('article:not([data-split="smoke"])').count()==expected
        assert page.locator('article[data-split="smoke"]').count()==120
        counts={}
        for value in ('all','old_train','new_train','calibration','old_dev','new_eval','smoke'):
            page.select_option('#filter',value)
            count=page.locator('article:not([hidden])').count();counts[value]=count
            required=expected if value=='all' else 120 if value=='smoke' else sum(r['split']==value for r in read_jsonl(mapping))
            assert count==required,(value,count,required)
        urls=page.locator('img').evaluate_all('(xs)=>[...new Set(xs.map(x=>x.src))]')
        for start in range(0,len(urls),80):
            good=page.evaluate('''async urls=>Promise.all(urls.map(src=>new Promise(resolve=>{const im=new Image();im.onload=()=>resolve(im.naturalWidth>0);im.onerror=()=>resolve(false);im.src=src})))''',urls[start:start+80])
            assert all(good),(start,good)
        page.select_option('#filter','new_train')
        page.locator('article:not([hidden]) details').first.locator('summary').first.click()
        page.screenshot(path=str(ART/('browser_final.png' if final else 'browser_development.png')))
        assert not errors,errors
        context.close();browser.close()
    out=ART/('browser_final.json' if final else 'browser_development.json')
    write_json(out,dict(status='passed',frozen_groups=21,sampled_ids=sampled,
        explicit_export_import_verified=True,error_expands_original_group=True,
        synthetic_receipts_discarded=True,real_receipts_imported=0,
        observation_filter_counts=counts,unique_images_decoded=len(urls),page_errors=errors,
        page_sha256=sha256(ART/'review.html'),observation_page_sha256=sha256(ART/'observations.html'),
        evidence_verified=False))
    print('Browser passed:',counts,'images',len(urls))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--final',action='store_true')
    main(p.parse_args().final)
