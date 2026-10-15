"""Validate the published trajectory review with real Chromium and local HTTP.

Usage: conda run -n spatialframe python scripts/check_trajectory_review.py --url
http://127.0.0.1:8766/trajectory/index.html --out NEW_JSON. Reads publication and
audit manifests; checks all images, filters and click-only raw loading, and saves
a screenshot. Does not claim the client's SSH forwarding was tested.
"""
import argparse
import json
from pathlib import Path
from mirrorframe.io import sha256,write_json


def main():
    from playwright.sync_api import sync_playwright
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url',required=True);parser.add_argument('--out',required=True)
    args=parser.parse_args();output=Path(args.out)
    if output.exists():raise FileExistsError(output)
    manifest=json.loads(Path('artifacts/trajectory_sft_v1/online_review.json').read_text())
    if sha256(manifest['output'])!=manifest['html_sha256']:raise ValueError('published HTML changed')
    with sync_playwright() as p:
        browser=p.chromium.launch(headless=True,args=['--no-sandbox','--disable-gpu'])
        page=browser.new_page(viewport=dict(width=1440,height=1000));errors=[];detail_requests=[]
        page.on('pageerror',lambda error:errors.append(str(error)))
        page.on('request',lambda request:detail_requests.append(request.url) if '/details/' in request.url else None)
        response=page.goto(args.url,wait_until='networkidle')
        if response.status!=200:raise ValueError('page unavailable')
        assert page.locator('article').count()==manifest['cards']==200
        assert page.locator('#summary tr').count()==13
        assert not detail_requests,'raw data fetched before expansion'
        images=page.evaluate('''async()=>{const urls=[...new Set([...document.querySelectorAll('img')].map(i=>i.src))];const bad=[];for(const url of urls){const im=new Image();im.src=url;try{await im.decode();if(!im.naturalWidth)bad.push(url)}catch(e){bad.push(url)}}return {count:urls.length,bad}}''')
        assert images['count']==len(manifest['images']) and not images['bad'],images
        filters={}
        for variant in ('initial','policy','control'):
            page.locator('#variant').select_option(variant)
            for baseline in ('C0','Fixed'):
                page.locator('#baseline').select_option(baseline)
                for value in ('all','dev_old','dev_new','body','screen','improved','harmed','called'):
                    page.locator('#filter').select_option(value)
                    if value=='all':expected=200
                    elif value in ('dev_old','dev_new'):expected=160 if value=='dev_old' else 40
                    elif value in ('body','screen'):expected=100
                    elif value=='called':expected=page.locator(f'article[data-{variant}-called="1"]').count()
                    else:expected=manifest['changes'][variant][baseline][value]
                    observed=page.locator('article:visible').count()
                    assert observed==expected,(variant,baseline,value,observed,expected)
                    filters[variant+'_'+baseline+'_'+value]=observed
            page.locator('#filter').select_option('all')
            first=page.locator('article').first
            assert first.locator('tr[data-variant]:visible').count()==4
            detail=first.locator(f'tr[data-variant="{variant}"] details').first
            detail.locator('summary').click()
            page.wait_for_function('(el)=>el.dataset.loaded==="yes"',arg=detail.element_handle())
            value=json.loads(detail.locator('pre').inner_text())
            assert value['checkpoint']==variant and value['turns']
            detail.locator('summary').click()
        assert len(detail_requests)==3,detail_requests
        page.locator('#showall').check()
        assert page.locator('article').first.locator('tr[data-variant]:visible').count()==12
        for anchor in page.locator('nav a').all():
            url=anchor.evaluate('(a)=>a.href');assert page.request.get(url).status==200
        page.locator('#showall').uncheck();page.locator('#variant').select_option('policy')
        page.locator('#filter').select_option('all')
        screenshot=output.with_suffix('.png');page.screenshot(path=str(screenshot))
        assert not errors,errors
        write_json(output,dict(status='passed',url=args.url,cards=200,summary_rows=12,images=images,
            filters=filters,raw_details_requested_after_click=len(detail_requests),no_raw_prefetch=True,
            first_stage_links_valid=True,page_errors=errors,screenshot=str(screenshot),screenshot_sha256=sha256(screenshot),
            html_sha256=manifest['html_sha256'],checker_sha256=sha256(__file__),
            scope='Server-local Chromium/HTTP validation, not client SSH end-to-end confirmation.'))
        browser.close()
        print(output)


if __name__=='__main__':main()
