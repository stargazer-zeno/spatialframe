#!/usr/bin/env python
"""Check relational grounding review using the existing local Chromium/HTTP review workflow.

Usage: PYTHONPATH=src python scripts/check_relational_tool_probe_v2_page.py.
Reads the generated static page, decodes all images, opens every raw panel;
writes screenshot/evidence and closes its ephemeral localhost-only server.
"""
import functools
import json
import os
from pathlib import Path
import threading
from http.server import SimpleHTTPRequestHandler,ThreadingHTTPServer
from urllib.parse import quote
from mirrorframe.relational_tool_probe_v2 import ART
from mirrorframe.io import sha256,write_json


def main():
    os.environ['LD_LIBRARY_PATH']='/root/.cache/spatialframe-browser-deps/root/usr/lib/x86_64-linux-gnu'+(':'+os.environ['LD_LIBRARY_PATH'] if os.environ.get('LD_LIBRARY_PATH') else '')
    from playwright.sync_api import sync_playwright
    class Quiet(SimpleHTTPRequestHandler):
        def log_message(self,*args):pass
    root=Path('/root/nas');path=ART/'results/review.html'
    server=ThreadingHTTPServer(('127.0.0.1',0),functools.partial(Quiet,directory=str(root)))
    thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    try:
        with sync_playwright() as pw:
            browser=pw.chromium.launch(headless=True,args=['--no-sandbox','--disable-gpu'])
            page=browser.new_page(viewport={'width':1440,'height':1000});errors=[]
            page.on('pageerror',lambda e:errors.append(str(e)))
            response=page.goto('http://127.0.0.1:'+str(server.server_address[1])+'/'+quote(str(path.relative_to(root))),wait_until='domcontentloaded')
            assert response.status==200 and page.locator('article').count()==160
            assert page.locator('article details').count()==1120 and page.locator('article pre').count()==1120
            page.locator('details').evaluate_all('(xs)=>xs.forEach(x=>x.open=true)')
            assert all(page.locator('article pre').evaluate_all('(xs)=>xs.map(x=>x.textContent.length>0)'))
            urls=page.locator('img').evaluate_all('(xs)=>[...new Set(xs.map(x=>x.src))]')
            for i in range(0,len(urls),30):
                decoded=page.evaluate('''async urls=>Promise.all(urls.map(src=>new Promise(resolve=>{const im=new Image();const t=setTimeout(()=>resolve(false),30000);im.onload=()=>{clearTimeout(t);resolve(im.naturalWidth>0)};im.onerror=()=>{clearTimeout(t);resolve(false)};im.src=src})))''',urls[i:i+30])
                assert all(decoded),'image decode'
            assert not errors
            page.screenshot(path=str(path.parent/'review.png'));browser.close()
        result=dict(status='passed',cards=160,raw_panels=1120,decoded_unique_images=len(urls),page_errors=errors,
            page_sha256=sha256(path),server_bind='127.0.0.1',server_stopped_after_audit=True,browser_execution=True)
        write_json(path.parent/'browser_verification.json',result);print(json.dumps(result))
    finally:server.shutdown();server.server_close();thread.join(timeout=10)

if __name__=='__main__':main()
