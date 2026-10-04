"""Verify processor inputs, actual outputs and browser view of overlay experiment.

Usage: python scripts/check_overlay_diagnostic.py inputs|results|browser|formats [--url URL].
Reads frozen protocol/images or completed compact results. Writes new verification
JSON alongside artifacts; never changes model outputs, original images or labels.
"""
import argparse
import hashlib
import json
from pathlib import Path

from mirrorframe.io import read_jsonl, sha256, write_json
from mirrorframe.paired_diagnostic import DATA, select, parse, model_input
from mirrorframe.overlay_diagnostic import ROOT, GROUPS, prompt, verify


def inputs():
    from PIL import Image
    from transformers import AutoProcessor
    import torch
    protocol=json.loads((ROOT/'protocol.json').read_text())
    checked=verify()
    processor=AutoProcessor.from_pretrained(protocol['model'],local_files_only=True)
    processor.image_processor.max_pixels=protocol['max_pixels']
    processor.image_processor.size['longest_edge']=protocol['max_pixels']
    manifest=json.loads((ROOT/'inputs.json').read_text())['samples']
    observations=[]
    for row in select(read_jsonl(DATA),'smoke'):
        record={}
        for group,spec in GROUPS.items():
            path=manifest[row['sample_id']]['images'][spec['image']]['path']
            with Image.open(path) as im:
                content=[dict(type='image',image=im.convert('RGB')),dict(type='text',text=prompt(row,group))]
            batch=processor.apply_chat_template([dict(role='user',content=content)],tokenize=True,
                add_generation_prompt=True,enable_thinking=False,return_dict=True,return_tensors='pt')
            pixels=batch['pixel_values']
            record[group]=dict(pixel_tensor_sha256=hashlib.sha256(pixels.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest(),
                pixel_tensor_shape=list(pixels.shape),image_grid=batch['image_grid_thw'].tolist(),
                input_tokens=int(batch['input_ids'].shape[1]),
                visual_tokens=int(batch['image_grid_thw'].prod(-1).sum().item()//processor.image_processor.merge_size**2))
        assert len({r['pixel_tensor_sha256'] for g,r in record.items() if g in ('A','D','V0','T','R')})==1
        assert record['VD']['pixel_tensor_sha256']==record['H']['pixel_tensor_sha256']
        assert len({record[g]['pixel_tensor_sha256'] for g in ('V0','VB','VC','VD')})==4
        assert len({r['visual_tokens'] for r in record.values()})==1
        observations.append(dict(sample_id=row['sample_id'],groups=record))
    return dict(verified=checked,processor_inputs=observations,
                conclusion='Actual preprocessor tensors change with overlays; image dimensions and visual-token counts are matched. No model inference in this check.')


def results(run_override=None):
    from mirrorframe.overlay_report import calculate, load
    from mirrorframe.paired_report import unique
    folder=ROOT/'results'
    run=Path(run_override or json.loads((ROOT/'execution.json').read_text())['path'])
    raw,config=load(run)
    gold=select(read_jsonl(DATA),'dev')
    compact={g:read_jsonl(folder/f'predictions_{g}.jsonl') for g in GROUPS}
    assert raw==compact
    recomputed,_=calculate(gold,compact)
    assert recomputed==json.loads((folder/'metrics.json').read_text())
    counts={}
    for g,rows in compact.items():
        by_id=unique(rows)
        correct={r['sample_id']:parse(by_id[r['sample_id']]['raw'].get('text',''))[0]==r['semantic_answer'] for r in gold}
        pairs={r['pair_id'] for r in gold}
        count=dict(total=sum(correct.values()),
                   body=sum(correct[r['sample_id']] for r in gold if r['frame']=='body'),
                   screen=sum(correct[r['sample_id']] for r in gold if r['frame']=='screen'),
                   pairs=sum(all(correct[r['sample_id']] for r in gold if r['pair_id']==pair) for pair in pairs))
        m=recomputed['groups'][g]
        assert count['total']/64==m['accuracy'] and count['pairs']/32==m['pair_accuracy']
        assert count['body']/32==m['frames']['body']['accuracy'] and count['screen']/32==m['frames']['screen']['accuracy']
        counts[g]=count
        for p in rows:
            if not (p.get('reason') or '').startswith('inference_failure:'):
                assert p['raw']['elapsed_seconds']>0 and p['raw']['generated_tokens']>0
                if config.get('execution_backend')=='cpu':
                    assert p['raw']['peak_gpu_bytes'] is None and p['raw']['peak_cpu_rss_bytes']>0
                else:
                    assert p['raw']['peak_gpu_bytes']>0
    for name,values in recomputed['comparisons'].items():
        a,b=name.split('_')
        assert values['wrong_to_right']-values['right_to_wrong']==counts[b]['total']-counts[a]['total']
        assert values['pairs']['wrong_to_right']-values['pairs']['right_to_wrong']==counts[b]['pairs']-counts[a]['pairs']
    index=json.loads((folder/'run_index.json').read_text())
    assert index['config']==config
    for name,digest in index['raw_files'].items():
        assert sha256(run/name)==digest
    for name,digest in config['protocol']['source_sha256'].items():
        assert sha256(run/'source_snapshot'/name)==digest
    indexed={g:unique(v) for g,v in compact.items()}
    for row in gold:
        sid=row['sample_id']
        assert len({indexed[g][sid]['raw']['visual_tokens'] for g in GROUPS})==1
        assert len({indexed[g][sid]['raw']['input_tokens'] for g in ('V0','VB','VC','VD')})==1
        assert indexed['T'][sid]['raw']['input_tokens']==indexed['H'][sid]['raw']['input_tokens']
        assert all(0<indexed[g][sid]['raw']['generated_tokens']<=64 for g in GROUPS)
    previous=json.loads(Path('artifacts/paired_diagnostic_v3/results/run_index.json').read_text())['runs']['A']['config']
    for field in ('model_metadata_sha256','weight_files','packages'):
        assert config['provenance'][field]==previous['provenance'][field]
    return dict(passed=True,dev_predictions=576,smoke_predictions=36,independent_integer_counts=counts,
                raw_equals_compact=True,all_metrics_bootstraps_recomputed=True,all_transitions_balanced=True,
                all_dev_visual_token_counts_matched=True,fair_comparison_input_token_counts_matched=True,
                all_outputs_within_registered_token_budget=True,model_and_dependencies_match_prior_baseline=True,
                frozen_source_snapshots_verified=True,data_sha256=sha256(DATA),evidence_verified=False)


def browser(url):
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        browser=p.chromium.launch(headless=True,args=['--no-sandbox','--disable-gpu'])
        page=browser.new_page(viewport={'width':1600,'height':1000})
        errors=[]
        page.on('pageerror',lambda e:errors.append(str(e)))
        page.goto(url)
        assert page.locator('article').count()==64
        assert page.locator('input,textarea,button,form').count()==0
        images=page.evaluate('''async()=>{const urls=[...new Set([...document.querySelectorAll('img')].map(i=>i.src))];const bad=[];for(const url of urls){const i=new Image();i.src=url;try{await i.decode();if(!i.naturalWidth)bad.push(url)}catch(e){bad.push(url)}}return{count:urls.length,bad}}''')
        assert images['count']==128 and not images['bad'],images
        filters={}
        for value in ('all','error','improve','harm'):
            page.locator('#filter').select_option(value)
            expected=64 if value=='all' else page.locator(f'article[data-{value}="1"]').count()
            assert page.locator('article:visible').count()==expected
            filters[value]=expected
        page.locator('#filter').select_option('all')
        assert page.locator('article tbody tr').count()==640
        assert not errors,errors
        # This server's documented user-local CJK font prevents unreadable tofu.
        cdp=page.context.new_cdp_session(page)
        cdp.send('DOM.enable')
        cdp.send('CSS.enable')
        document=cdp.send('DOM.getDocument')
        heading=cdp.send('DOM.querySelector',dict(nodeId=document['root']['nodeId'],selector='h1'))
        fonts=cdp.send('CSS.getPlatformFontsForNode',dict(nodeId=heading['nodeId']))['fonts']
        assert any('WenQuanYi' in f['familyName'] and f['glyphCount']>0 for f in fonts),fonts
        screenshot=Path('artifacts/tool_views/overlay_diagnostic_v1/review_screenshot.png')
        page.screenshot(path=str(screenshot))
        result=dict(passed=True,browser_version=browser.version,images=images,filters=filters,
                    page_errors=errors,screenshot=str(screenshot),read_only=True,heading_platform_fonts=fonts)
        browser.close()
        return result


def formats():
    from mirrorframe.overlay_report import sensitivity_answer
    from mirrorframe.paired_report import unique
    gold=select(read_jsonl(DATA),'dev')
    folder=ROOT/'results'
    groups,answers,cases={}, {}, []
    hashes={g:sha256(folder/f'predictions_{g}.jsonl') for g in GROUPS}
    for g in GROUPS:
        records=unique(read_jsonl(folder/f'predictions_{g}.jsonl'))
        # Blind format decoding occurs before any comparison with the gold.
        answers[g]={sid:sensitivity_answer(p['raw'].get('text','')) for sid,p in records.items()}
        correct={r['sample_id']:answers[g][r['sample_id']]==r['semantic_answer'] for r in gold}
        groups[g]=dict(total=sum(correct.values()),
                       body=sum(correct[r['sample_id']] for r in gold if r['frame']=='body'),
                       screen=sum(correct[r['sample_id']] for r in gold if r['frame']=='screen'),
                       pairs=sum(all(correct[r['sample_id']] for r in gold if r['pair_id']==pair) for pair in {r['pair_id'] for r in gold}))
        for row in gold:
            sid=row['sample_id']
            if parse(records[sid]['raw'].get('text',''))[1]:
                cases.append(dict(group=g,sample_id=sid,frame=row['frame'],
                    content_answer=answers[g][sid],accepted_answer=row['semantic_answer'],
                    content_correct=correct[sid],primary_still_scored_wrong=True))
    changed={a+'_'+b:[dict(sample_id=r['sample_id'],before=answers[a][r['sample_id']],
                     after=answers[b][r['sample_id']],accepted_answer=r['semantic_answer'])
                     for r in gold if r['frame']=='body' and answers[a][r['sample_id']]!=answers[b][r['sample_id']]]
             for a,b in [('V0','VD'),('VD','H')]}
    assert hashes=={g:sha256(folder/f'predictions_{g}.jsonl') for g in GROUPS}
    return dict(posthoc=True,main_metrics_changed=False,raw_files_unchanged=True,raw_sha256=hashes,
                rule='Only remove exact ```json ... ``` outer fences, then apply original strict JSON parser. No gold-dependent repair.',
                groups=groups,format_cases=cases,body_content_changes=changed,evidence_verified=False)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['inputs','results','browser','formats'])
    parser.add_argument('--url',default='http://127.0.0.1:8765/artifacts/overlay_diagnostic_v1/results/review.html')
    parser.add_argument('--run',help='completed run override, including a complete registered CPU suite')
    args=parser.parse_args()
    output=ROOT/(args.mode+'_verification.json')
    if output.exists():
        raise FileExistsError(output)
    result=browser(args.url) if args.mode=='browser' else inputs() if args.mode=='inputs' else formats() if args.mode=='formats' else results(args.run)
    write_json(output,result)
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
