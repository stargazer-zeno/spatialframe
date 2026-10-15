"""Independently count frozen teacher outcomes and test the blind review page.

Usage: python scripts/check_query_opportunity_audit.py --out NEW_JSON
Requires the repository HTTP server on 8765 and installed Playwright/Chromium;
on this host set LD_LIBRARY_PATH to the existing browser dependency directory.
Inputs: audit manifest, raw teachers and HTML; output: counts/browser verification.
Synthetic form exports are discarded and never count as human review.
"""
import argparse
import json,hashlib
from pathlib import Path
from collections import Counter
from playwright.sync_api import sync_playwright
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--out',type=Path,required=True)
args=parser.parse_args()
if args.out.exists():raise FileExistsError(args.out)
root=Path('artifacts/query_opportunity_audit_v1')
manifest=json.loads((root/'manifest.json').read_text())
for file,sha in manifest['inputs'].items():assert hashlib.sha256(Path(file).read_bytes()).hexdigest()==sha
for name,sha in manifest['outputs'].items():assert hashlib.sha256((root/name).read_bytes()).hexdigest()==sha
r=lambda p:[json.loads(s) for s in Path(p).read_text().splitlines()]
gold={x['sample_id']:x for x in r('data/annotations/assisted_reviewed_v3/pairs.jsonl') if x['split']=='train'}
pred={g:{x['sample_id']:json.loads(x['raw']['text'])['semantic_answer'] for x in r('artifacts/trajectory_sft_v1/teacher_'+g+'/raw.jsonl')} for g in ['C0','ST']}
counts=Counter()
for sid,row in gold.items():
 a=pred['C0'][sid]==row['semantic_answer'];b=pred['ST'][sid]==row['semantic_answer'];counts['both_correct' if a and b else 'harm' if a else 'correction' if b else 'both_wrong']+=1
summary=json.loads((root/'summary.json').read_text());assert counts==summary['all']['outcomes']
with sync_playwright() as p:
 browser=p.chromium.launch(headless=True,args=['--no-sandbox','--disable-gpu']);page=browser.new_page();errors=[]
 page.on('pageerror',lambda e:errors.append(str(e)))
 url='http://127.0.0.1:8765/artifacts/query_opportunity_audit_v1/blind_review.html'
 assert page.goto(url,wait_until='networkidle').status==200
 assert page.locator('article').count()==40
 images=page.evaluate('''async()=>{const urls=[...document.querySelectorAll('img')].map(x=>x.src);for(const url of urls){let i=new Image();i.src=url;await i.decode();if(!i.naturalWidth)throw Error(url);}return urls.length}''')
 details=page.locator('details').count()
 if details:page.locator('summary').first.click();assert page.locator('svg').first.is_visible()
 page.locator('#reviewer').fill('SOFTWARE_TEST_NOT_HUMAN_REVIEW')
 page.locator('textarea').first.fill('SYNTHETIC_EXPORT_CHECK')
 with page.expect_download() as d:page.locator('button').click()
 exported=json.loads(Path(d.value.path()).read_text());assert len(exported['records'])==40
 assert sum(x['notes'] is not None for x in exported['records'])==1
 assert not errors
 browser.close()
result=dict(status='passed',input_hashes=len(manifest['inputs']),output_hashes=len(manifest['outputs']),independent_raw_counts=dict(counts),
 browser=dict(cards=40,decoded_images=images,overlays=details,export_test='synthetic values only; discarded, not human evidence',page_errors=errors,url=url),human_review_completed=0,scope='server-local only; client SSH not tested',checker_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
args.out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n');print(json.dumps(result))
