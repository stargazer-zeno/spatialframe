"""Audit completed six-group SFT and actual browser results without GPU work.

Usage: python scripts/check_visual_sft_delivery.py --resource-root PARENT
[--launch artifacts/visual_sft_v1/launch.json] [--preflight].
Preflight checks dependencies/browser/service only and never writes acceptance.
Final mode reuses training and inference audits, checks executed source hashes,
actual test logs and 490-card results; writes new acceptance.json/png beside launch.
"""
import argparse
from collections import Counter
import importlib.util
import json
import os
from pathlib import Path
import re
import socket
import sys
import time
from urllib.request import urlopen

BROWSER_LIB = '/root/.cache/spatialframe-browser-deps/root/usr/lib/x86_64-linux-gnu'
GROUPS = {'V320', 'V320-Repeat', 'V640', 'R640', 'T640', 'D640'}
CORE_MODULES = ('visual_training.py', 'visual_sft_eval.py', 'model.py', 'trajectory_dialogue.py')


def read(path):
    return json.loads(Path(path).read_text())


def require_terminal(config):
    """Reject current/partial jobs before expensive audits or artifact writes."""
    output = Path(config['output'])
    stage = read(output/'stage_status.json')
    if stage['status'] != 'experiments_complete_pending_acceptance':
        raise ValueError('experiments not terminal and successful: '+stage['status'])
    if stage.get('report_exit_code') != 0 or stage.get('tests_exit_code') != 0:
        raise ValueError('report or final unittest did not exit successfully')
    assigned = [g for worker in config['workers'] for g in worker['groups']]
    if len(assigned) != 6 or set(assigned) != GROUPS:
        raise ValueError('six unique frozen groups required')
    for i, worker in enumerate(config['workers']):
        state = read(output/f'worker_{i}.json')
        if state['status'] != 'complete' or set(state['groups']) != set(worker['groups']):
            raise ValueError('worker incomplete')
        for group in worker['groups']:
            record = state['groups'][group]
            if record['status'] != 'complete' or record['exit_code'] != 0:
                raise ValueError('group incomplete: '+group)
            if read(output/group/'training/status.json')['status'] != 'training_complete':
                raise ValueError('training incomplete: '+group)
            if read(output/group/'evaluation/status.json')['status'] != 'complete':
                raise ValueError('evaluation incomplete: '+group)
    return output


def unittest_result(path):
    """Parse the actual final unittest summary rather than a planned count."""
    text = Path(path).read_text()
    matches = list(re.finditer(r'^Ran (\d+) tests? in ([\d.]+)s\s*$', text, re.M))
    if len(matches) != 1:
        raise ValueError('one actual full unittest summary required')
    match = matches[0]
    # unittest writes its summary to stderr; buffered fixture stdout can be
    # flushed after that summary in the merged controller log.
    tail = text[match.end():].lstrip()
    success = re.match(r'OK(?: \([^\n]*\))?(?:\n|$)', tail)
    if success is None or re.search(r'^FAILED\b', text, re.M):
        raise ValueError('final unittest log not successful')
    return dict(tests=int(match[1]), seconds=float(match[2]), result=success.group(0).strip())


def source_identity(directory):
    """Check executed source snapshots, preserving historical Git metadata."""
    from mirrorframe.io import sha256
    directory = Path(directory)
    config = read(directory/'config.json')
    recorded = config.get('provenance', {}).get('source_sha256', {})
    if not recorded or any(name not in recorded for name in CORE_MODULES):
        raise ValueError('executed source provenance incomplete: '+str(directory))
    snapshot = directory/'source_snapshot'
    actual = {p.name: sha256(p) for p in snapshot.glob('*.py')}
    if actual != recorded:
        raise ValueError('executed source snapshot differs: '+str(directory))
    return dict(snapshot=str(snapshot), modules=len(actual), source_sha256=actual,
                recorded_source_commit=config.get('source_commit'),
                note='Snapshot hashes identify executed modules; Git metadata may refer to resource-root after chdir')


def preflight(root, url):
    for module in ('mirrorframe.visual_training', 'mirrorframe.visual_sft_report', 'playwright.sync_api', 'safetensors'):
        if importlib.util.find_spec(module) is None:
            raise ValueError('missing runtime dependency: '+module)
    if not Path(BROWSER_LIB).is_dir():
        raise ValueError('existing browser library cache missing')
    os.environ['LD_LIBRARY_PATH'] = BROWSER_LIB + (':'+os.environ['LD_LIBRARY_PATH'] if os.environ.get('LD_LIBRARY_PATH') else '')
    from playwright.sync_api import sync_playwright
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True, args=['--no-sandbox', '--disable-gpu'])
        browser.close()
    with urlopen(url, timeout=15) as response:
        if response.status != 200:
            raise ValueError('existing readonly service unavailable')
    return dict(status='preflight_only', dependencies_available=True, chromium_launched=True,
                readonly_service=url, formal_acceptance_run=False, evidence_verified=False)


def browser_check(url, screenshot):
    from playwright.sync_api import sync_playwright
    errors=[]
    with sync_playwright() as pw:
        browser=pw.chromium.launch(headless=True,args=['--no-sandbox','--disable-gpu'])
        context=browser.new_context(viewport={'width':1440,'height':1000})
        page=context.new_page();page.on('pageerror',lambda e:errors.append(str(e)))
        response=page.goto(url,wait_until='domcontentloaded',timeout=120000)
        if response is None or response.status != 200:
            raise ValueError('actual result page did not load')
        cards=page.locator('article').count()
        if cards != 490:raise ValueError('expected actual 490 result cards')
        expected=page.locator('article').evaluate_all('(xs)=>xs.map(x=>({split:x.dataset.split,change:x.dataset.change}))')
        counts={}
        for split in ('all','calibration','old_dev','new_eval'):
            for change in ('all','improve','harm','same'):
                page.select_option('#split',split);page.select_option('#change',change)
                actual=page.locator('article:not([hidden])').count()
                wanted=sum((split=='all' or r['split']==split) and (change=='all' or r['change']==change) for r in expected)
                if actual != wanted:raise ValueError('filter mismatch: '+split+'/'+change)
                counts[split+'/'+change]=actual
        if {s:counts[s+'/all'] for s in ('calibration','old_dev','new_eval')} != dict(calibration=106,old_dev=200,new_eval=184):
            raise ValueError('page split denominator differs')
        urls=page.locator('img').evaluate_all('(xs)=>[...new Set(xs.map(x=>x.src))]')
        if not urls:raise ValueError('page has no actual observation images')
        for start in range(0,len(urls),60):
            good=page.evaluate('''async urls=>Promise.all(urls.map(src=>new Promise(resolve=>{const im=new Image();const timer=setTimeout(()=>resolve(false),60000);im.onload=()=>{clearTimeout(timer);resolve(im.naturalWidth>0&&im.naturalHeight>0)};im.onerror=()=>{clearTimeout(timer);resolve(false)};im.src=src})))''',urls[start:start+60])
            if not all(good):raise ValueError('actual image decode failed at batch '+str(start))
        page.select_option('#split','all');page.select_option('#change','all')
        details=page.locator('article details');expanded=0
        for index in sorted({0,details.count()//2,details.count()-1}):
            item=details.nth(index);item.locator('summary').click()
            if not item.evaluate('(x)=>x.open') or not item.locator('pre').inner_text():
                raise ValueError('raw expansion failed')
            expanded+=1
        page.screenshot(path=str(screenshot))
        if errors:raise ValueError('browser page errors: '+repr(errors))
        context.close();browser.close()
    return dict(cards=cards,filters=counts,unique_images_decoded=len(urls),raw_panels_expanded=expanded,page_errors=errors,url=url)


def audit(config):
    from mirrorframe.io import read_jsonl, sha256
    from mirrorframe.visual_training import verify
    from mirrorframe.visual_sft_report import audit_run, summarize
    from mirrorframe.visual_training_prep import MATRIX
    output=require_terminal(config)
    training={};initial=set();cells={};raws=0;sources={};core_hashes=set()
    labels={r['question_id']:r for r in read_jsonl(Path(config['questions'])/'supervision.jsonl')}
    aggregate=read(output/'results/metrics.json')['metrics']
    for group in sorted(GROUPS):
        tr=output/group/'training';evaluation=output/group/'evaluation'
        sources[group] = dict(training=source_identity(tr), evaluation=source_identity(evaluation),
                              worker_checkout=next(w['checkout'] for w in config['workers'] if group in w['groups']))
        for phase in ('training', 'evaluation'):
            core_hashes.add(tuple(sources[group][phase]['source_sha256'][name] for name in CORE_MODULES))
        checked=verify(tr);summary=read(tr/'training.json');tc=read(tr/'config.json')
        if tc['group']!=group or tc['smoke'] or checked['group']!=group:
            raise ValueError('formal training identity differs')
        if tc['protocol'] != read(config['protocol']):raise ValueError('training protocol differs')
        initial.add(summary['initial_trainable_sha256'])
        training[group]=dict(audit=checked,training_sha256=sha256(tr/'training.json'),
                             adapter_sha256=summary['adapter_sha256'],
                             initial_trainable_sha256=summary['initial_trainable_sha256'],
                             final_trainable_sha256=summary['final_trainable_sha256'])
        ec,items,views,records=audit_run(evaluation)
        if ec['group']!=group or ec['variants']!=MATRIX[group] or ec['adapter']['path']!=str((tr/'adapter').resolve()):
            raise ValueError('evaluation/checkpoint/matrix identity differs')
        if Path(ec['questions']).resolve()!=Path(config['questions']).resolve() or ec['protocol_sha256']!=sha256(config['protocol']):
            raise ValueError('evaluation inputs differ')
        if len(items)!=490 or Counter(r['split'] for r in items)!=dict(calibration=106,old_dev=200,new_eval=184):
            raise ValueError('evaluation source denominator differs')
        raws+=len(records)
        for variant in MATRIX[group]:
            cells[group+'/'+variant]=len([r for r in records if r['variant']==variant])
            for split in ('calibration','old_dev','new_eval'):
                gold=[dict(r,semantic_answer=labels[r['question_id']]['semantic_answer']) for r in items if r['split']==split]
                ids={r['question_id'] for r in gold}
                metrics,_=summarize(gold,[r for r in records if r['variant']==variant and r['question_id'] in ids])
                if any(metrics[k]!=aggregate[split][group+'/'+variant][k] for k in ('n','correct','pair_n','pair_correct')):
                    raise ValueError('published integer metrics differ from real raw')
    steps=sum(v['audit']['optimizer_steps'] for v in training.values())
    sequences=sum(v['audit']['micro_steps'] for v in training.values())
    if len(initial)!=1 or len(core_hashes)!=1 or steps!=1760 or sequences!=14080 or len(cells)!=19 or raws!=9310:
        raise ValueError('full totals, common initialization or executed core source differ')
    tests=unittest_result(output/'tests_delivery.log')
    return dict(training=training,cells=cells,answers=raws,optimizer_steps=steps,micro_steps=sequences,
                common_initial_lora_sha256=next(iter(initial)),unittest=dict(**tests,sha256=sha256(output/'tests_delivery.log')),
                executed_sources=sources, common_core_source_sha256=dict(zip(CORE_MODULES,next(iter(core_hashes)))),
                metrics_sha256=sha256(output/'results/metrics.json'),page_sha256=sha256(output/'results/review.html'))


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resource-root',default='/root/nas/spatialframe_tasks/visual-assistance-prep')
    parser.add_argument('--launch',default='artifacts/visual_sft_v1/launch.json')
    parser.add_argument('--service',default='http://127.0.0.1:8776')
    parser.add_argument('--preflight',action='store_true');args=parser.parse_args(argv)
    root=Path(args.resource_root).resolve();os.chdir(root);sys.path.insert(0,str(root/'src'))
    launch=Path(args.launch).resolve();config=read(launch)
    if Path(config['resource_root']).resolve()!=root:raise ValueError('resource-root differs from launch')
    if not args.preflight:require_terminal(config)
    dependency=preflight(root,args.service+'/')
    if args.preflight:print(json.dumps(dependency,ensure_ascii=False));return
    target=launch.parent/'acceptance.json';screenshot=launch.parent/'acceptance.png'
    if target.exists() or screenshot.exists():raise FileExistsError('preserve previous acceptance artifacts')
    result=audit(config)
    from mirrorframe.io import sha256, write_json
    page=Path(config['output'])/'results/review.html'
    relative=page.resolve().relative_to(root)
    from urllib.parse import quote
    browser=browser_check(args.service+'/'+quote(str(relative)),screenshot)
    write_json(target,dict(status='passed',checked_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
        host=socket.gethostname(),pid=os.getpid(),launch_sha256=sha256(launch),
        audit=result,browser=browser,screenshot_sha256=sha256(screenshot),
        verifier_sha256=sha256(Path(__file__)),evidence_verified=False,
        scope='Actual completed development experiment acceptance; no independent generalization claim'))
    print('Actual experiment acceptance passed:',target)


if __name__=='__main__':
    main()
