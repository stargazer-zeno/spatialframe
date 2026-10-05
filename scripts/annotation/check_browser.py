"""Verify assisted review interactions in isolated browser storage.

Usage: python scripts/annotation/check_browser.py [--page URL] [--out JSON].
Consumes a locally served review page; writes a verification summary and temporary
synthetic exports, never submits or accepts human annotations.
"""
import argparse
import json
from pathlib import Path
from playwright.sync_api import sync_playwright

def main():
 parser=argparse.ArgumentParser(description=__doc__)
 parser.add_argument('--page',default='http://127.0.0.1:8765/artifacts/annotation_assisted_v1/index.html')
 parser.add_argument('--out',default='artifacts/annotation_assisted_v1/browser_verification.json')
 args=parser.parse_args()
 with sync_playwright() as p:
  browser=p.chromium.launch(headless=True,args=['--no-sandbox']);ctx=browser.new_context(accept_downloads=True,viewport={'width':1440,'height':1100});page=ctx.new_page();errs=[];page.on('pageerror',lambda e:errs.append(str(e)))
  page.goto(args.page);page.wait_for_function('pic !== null')
  page.evaluate("localStorage.setItem('mirrorframe_v1_preservation_sentinel','unchanged')")
  page.locator('#review-name').fill('browser_test_only');page.locator('#load').click();page.wait_for_function('pic !== null')
  # Select an answerable candidate without changing the stored packet.
  ix=page.evaluate('rows.findIndex(r=>r.answerable===true && errors(r).length===0)');assert ix>=0
  page.locator('#list').select_option(str(ix));page.wait_for_function('pic !== null')
  page.locator('#checked').check();page.locator('#confirm').click()
  assert page.evaluate('rows.filter(r=>r.status==="human_reviewed").length')==1
  page.reload();page.locator('#review-name').fill('browser_test_only');page.locator('#load').click();page.wait_for_function('pic !== null')
  assert page.evaluate('rows.filter(r=>r.status==="human_reviewed").length')==1
  page.locator('#list').select_option(str(ix));page.wait_for_function('pic !== null')
  page.locator('#notes').fill('browser smoke edit')
  assert page.evaluate('current().status')=='pending'
  assert page.evaluate('current().review_history.length')==1
  # Real pointer input in original pixel coordinates.
  page.locator('#mode').select_option('target_box');box=page.locator('#canvas').bounding_box()
  page.mouse.move(box['x']+box['width']*.3,box['y']+box['height']*.3);page.mouse.down();page.mouse.move(box['x']+box['width']*.5,box['y']+box['height']*.5);page.mouse.up()
  b=page.evaluate('current().target_box');w=page.evaluate('current().image_width');assert abs(b[0]-.3*w)<2 and abs(b[2]-.5*w)<2
  page.locator('#mode').select_option('adjust');page.mouse.move(box['x']+box['width']*.4,box['y']+box['height']*.4);page.mouse.down();page.mouse.move(box['x']+box['width']*.45,box['y']+box['height']*.45);page.mouse.up()
  assert page.evaluate('current().target_box[0]')>b[0]
  page.locator('#mode').select_option('point');page.locator('#point').select_option('left_shoulder');page.mouse.click(box['x']+box['width']*.4,box['y']+box['height']*.3)
  assert page.evaluate('current().keypoints.left_shoulder !== null')
  page.locator('#clear').click();assert page.evaluate('current().keypoints.left_shoulder === null')
  page.locator('#zoom').select_option('2');page.locator('#overlay').uncheck();page.locator('#overlay').check()
  with page.expect_download() as dl:page.locator('#export').click()
  dl.value.save_as('/tmp/spatialframe-browser-export.jsonl')
  page.locator('#import').set_input_files('/tmp/spatialframe-browser-export.jsonl')
  assert page.evaluate("localStorage.getItem('mirrorframe_v1_preservation_sentinel')")=='unchanged'
  # Reject a backup with modified machine provenance without replacing loaded rows.
  exported=[json.loads(x) for x in Path('/tmp/spatialframe-browser-export.jsonl').read_text().splitlines()]
  exported[0]['machine']['origin']='forged_human'
  Path('/tmp/spatialframe-browser-bad.jsonl').write_text('\n'.join(json.dumps(r) for r in exported)+'\n')
  dialogs=[]
  page.on('dialog',lambda d:(dialogs.append(d.message),d.dismiss()))
  page.locator('#import').set_input_files('/tmp/spatialframe-browser-bad.jsonl')
  page.wait_for_function("document.getElementById('import').value === ''")
  assert dialogs and '不匹配' in dialogs[-1]
  assert page.evaluate('rows[0].machine.origin')!='forged_human'
  assert not errs,errs
  # All image URLs must load. Fetch/decode, not just HTTP status.
  image_errors=page.evaluate('''async()=>{let bad=[];for(let [id,url] of Object.entries(data.views)){let im=new Image();im.src=url;try{await im.decode()}catch(e){bad.push(id)}}return bad}''');assert not image_errors,image_errors
  page.screenshot(path='/tmp/spatialframe-review-ui.png',full_page=True)
  result={'browser':'chromium','page':args.page,'samples':page.evaluate('rows.length'),'errors':errs,'all_images_loaded':True,'confirmation_reload_edit_history':True,'pointer_box_and_keypoint_edits':True,'export_import':True,'old_storage_preserved':True,'tampered_import_rejected':True,'human_submissions_created':False}
  Path(args.out).write_text(json.dumps(result,indent=2));print(json.dumps(result));browser.close()
if __name__=='__main__':main()
