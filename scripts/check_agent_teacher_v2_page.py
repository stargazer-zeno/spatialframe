#!/usr/bin/env python
"""Verify real Agent-v2 review pages and images in local Chromium.

Usage: python scripts/check_agent_teacher_v2_page.py [--teacher-only].
Starts an ephemeral 127.0.0.1 HTTP server on a free port rooted at shared NAS,
checks all cards/images/raw panels/filter combinations, then stops that server.
Uses installed browser/dependencies only; outputs bound JSON and screenshots.
"""
import argparse
import functools
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import sys
import threading
from urllib.parse import quote
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from mirrorframe.io import sha256,write_json
ART=ROOT/'artifacts/agent_teacher_v2'


def verify_page(browser,path,base_url,server_root,expected_cards):
    page=browser.new_page(viewport={'width':1440,'height':1000});errors=[]
    page.on('pageerror',lambda error:errors.append(str(error)))
    url=base_url+'/'+quote(str(path.relative_to(server_root)))
    response=page.goto(url,wait_until='domcontentloaded')
    if not response or response.status!=200:raise ValueError('review page not served')
    if page.locator('article').count()!=expected_cards:raise ValueError('card count mismatch')
    if page.locator('article pre').count()!=expected_cards:raise ValueError('raw panels missing')
    attrs=page.locator('article').evaluate_all('(xs)=>xs.map(x=>({...x.dataset}))')
    filters={}
    if expected_cards==490:
        for comparison in ('control','direct','fixed'):
            for split in ('all','calibration','old_dev','new_eval'):
                for change in ('all','improve','harm','same'):
                    page.select_option('#comparison',comparison);page.select_option('#split',split);page.select_option('#change',change)
                    n=sum((split=='all' or x['split']==split) and (change=='all' or x[comparison]==change) for x in attrs)
                    if page.locator('article:not([hidden])').count()!=n:raise ValueError('comparison filter mismatch')
                    filters[comparison+'/'+split+'/'+change]=n
        page.select_option('#comparison','control');page.select_option('#split','all')
    else:
        for change in ('all','improve','harm','same'):
            page.select_option('#change',change)
            n=sum(change=='all' or x['change']==change for x in attrs)
            if page.locator('article:not([hidden])').count()!=n:raise ValueError('teacher filter mismatch')
            filters[change]=n
    page.select_option('#change','all')
    urls=page.locator('img').evaluate_all('(xs)=>[...new Set(xs.map(x=>x.src))]')
    for i in range(0,len(urls),30):
        results=page.evaluate('''async urls=>Promise.all(urls.map(src=>new Promise(resolve=>{const im=new Image();const timer=setTimeout(()=>resolve(false),30000);im.onload=()=>{clearTimeout(timer);resolve(im.naturalWidth>0)};im.onerror=()=>{clearTimeout(timer);resolve(false)};im.src=src})))''',urls[i:i+30])
        if not all(results):raise ValueError('actual image decode failed')
    if errors:raise ValueError('page javascript errors: '+repr(errors))
    page.screenshot(path=str(path.parent/'review.png'))
    result=dict(status='passed',review_sha256=sha256(path),cards=expected_cards,decoded_unique_images=len(urls),
        filters=filters,page_errors=errors,browser_execution=True,server_bind='127.0.0.1',server_stopped_after_audit=True)
    page.close();return result


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--teacher-only',action='store_true');args=parser.parse_args()
    dependencies='/root/.cache/spatialframe-browser-deps/root/usr/lib/x86_64-linux-gnu'
    os.environ['LD_LIBRARY_PATH']=dependencies+(':'+os.environ['LD_LIBRARY_PATH'] if os.environ.get('LD_LIBRARY_PATH') else '')
    from playwright.sync_api import sync_playwright
    server_root=Path('/root/nas')
    class Quiet(SimpleHTTPRequestHandler):
        def log_message(self,*args):pass
    handler=functools.partial(Quiet,directory=str(server_root))
    server=ThreadingHTTPServer(('127.0.0.1',0),handler)
    thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    base='http://127.0.0.1:'+str(server.server_address[1])
    try:
        with sync_playwright() as pw:
            browser=pw.chromium.launch(headless=True,args=['--no-sandbox','--disable-gpu'])
            checks=[(ART/'teacher_audit/review.html',1280)]
            if not args.teacher_only:checks.append((ART/'results/review.html',490))
            for path,cards in checks:
                result=verify_page(browser,path,base,server_root,cards)
                write_json(path.parent/'browser_verification.json',result)
                print(json.dumps(result,ensure_ascii=False),flush=True)
            browser.close()
    finally:server.shutdown();server.server_close();thread.join(timeout=10)

if __name__=='__main__':main()
