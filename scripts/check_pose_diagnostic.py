"""Verify pose tensors, independently counted results and actual review images.

Usage: python scripts/check_pose_diagnostic.py inputs|results|browser.
Reads frozen inputs or a completed pose run; writes new verification JSON.
No model answers, original data or frozen inference dependencies are changed.
"""
import argparse
import hashlib
import json
from pathlib import Path
from mirrorframe.io import read_jsonl,sha256,write_json
from mirrorframe.paired_diagnostic import DATA,select,parse
from mirrorframe.pose_diagnostic import ROOT,GROUPS,prompt,verify


def inputs():
    from PIL import Image
    from transformers import AutoProcessor
    import torch
    protocol=json.loads((ROOT/'protocol.json').read_text())
    verified=verify()
    proc=AutoProcessor.from_pretrained(protocol['model'],local_files_only=True)
    proc.image_processor.max_pixels=protocol['max_pixels']
    proc.image_processor.size['longest_edge']=protocol['max_pixels']
    manifest=json.loads((ROOT/'inputs.json').read_text())['samples']
    checked=[]
    for row in select(read_jsonl(DATA),'smoke'):
        record={}
        for g,spec in GROUPS.items():
            with Image.open(manifest[row['sample_id']]['images'][spec['image']]['path']) as im:
                content=[dict(type='image',image=im.convert('RGB')),dict(type='text',text=prompt(row,g))]
            batch=proc.apply_chat_template([dict(role='user',content=content)],tokenize=True,
                add_generation_prompt=True,enable_thinking=False,return_dict=True,return_tensors='pt')
            record[g]=dict(pixel_tensor_sha256=hashlib.sha256(batch['pixel_values'].contiguous().view(torch.uint8).numpy().tobytes()).hexdigest(),
                visual_tokens=int(batch['image_grid_thw'].prod(-1).sum().item()//proc.image_processor.merge_size**2),
                input_tokens=int(batch['input_ids'].shape[1]))
        for a,b in [('A','N'),('VD','C'),('G','GN'),('I','IN')]:
            assert record[a]['pixel_tensor_sha256']==record[b]['pixel_tensor_sha256']
        assert record['G']['pixel_tensor_sha256']!=record['I']['pixel_tensor_sha256']
        assert record['A']['pixel_tensor_sha256']!=record['VD']['pixel_tensor_sha256']
        assert len({v['visual_tokens'] for v in record.values()})==1
        assert len({record[g]['input_tokens'] for g in ('C','P','S','F','G','I')})==1
        checked.append(dict(sample_id=row['sample_id'],groups=record))
    old=json.loads(Path('artifacts/overlay_diagnostic_v1/inputs.json').read_text())['samples']
    for sid,item in manifest.items():
        assert item['images']['VD']['sha256']==old[sid]['images']['D']['sha256']
        for g in ('A','VD'): assert item['groups'][g]['prompt_sha256']==old[sid]['groups'][g]['prompt_sha256']
    return dict(verified=verified,processor_inputs=checked,old_baselines_exact=True)


def results():
    from mirrorframe.pose_report import load,calculate,audit
    from mirrorframe.paired_report import unique
    selection=ROOT/'selection.json'
    run=Path(json.loads((selection if selection.exists() else ROOT/'execution.json').read_text())['path'])
    records,config=load(run)
    gold=select(read_jsonl(DATA),'dev')
    folder=ROOT/'results'
    for split,groups in records.items():
        for g,pred in groups.items(): assert pred==read_jsonl(folder/f'{split}_{g}.jsonl')
    recomputed,_=calculate(gold,records['dev'])
    assert recomputed==json.loads((folder/'metrics.json').read_text())
    counts={}
    for g,pred in records['dev'].items():
        by_id=unique(pred)
        correct={r['sample_id']:parse(by_id[r['sample_id']]['raw'].get('text',''))[0]==r['semantic_answer'] for r in gold}
        pairs={r['pair_id'] for r in gold}
        counts[g]=dict(total=sum(correct.values()),body=sum(correct[r['sample_id']] for r in gold if r['frame']=='body'),
            screen=sum(correct[r['sample_id']] for r in gold if r['frame']=='screen'),
            pairs=sum(all(correct[r['sample_id']] for r in gold if r['pair_id']==p) for p in pairs))
        m=recomputed['groups'][g];c=counts[g]
        assert c['total']/64==m['accuracy'] and c['pairs']/32==m['pair_accuracy']
        assert c['body']/32==m['frames']['body']['accuracy'] and c['screen']/32==m['frames']['screen']['accuracy']
    return dict(independent_counts=counts,metrics_recomputed=True,raw_compact_equal=True,audit=audit(gold,records['dev']),config_sha256=sha256(run/'config.json'))


def browser():
    from playwright.sync_api import sync_playwright
    url='http://127.0.0.1:8765/artifacts/pose_diagnostic_v1/results/review.html'
    with sync_playwright() as pw:
        browser=pw.chromium.launch(headless=True,args=['--no-sandbox'])
        page=browser.new_page(viewport=dict(width=1440,height=1000))
        response=page.goto(url,wait_until='networkidle')
        assert response.status==200
        images=page.evaluate('''async()=>{const imgs=[...document.images];await Promise.all(imgs.map(async i=>{i.loading='eager';await i.decode()}));return imgs.map(i=>({src:i.getAttribute('src'),width:i.naturalWidth,height:i.naturalHeight}))}''')
        assert len(images)==448 and all(i['width']>0 for i in images)
        assert page.locator('article').count()==64
        for label,count in [('body',32),('screen',32),('全部',64)]:
            page.get_by_role('button',name=label,exact=True).click()
            assert page.locator('article:visible').count()==count
        assert page.locator('input,textarea,select').count()==0
        page.screenshot(path='artifacts/tool_views/pose_diagnostic_v1/review_screenshot.png')
        browser.close()
    return dict(url=url,decoded_images=len(images),cards=64,filters_verified=True,read_only=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('mode',choices=['inputs','results','browser']);args=parser.parse_args()
    destination=ROOT/(args.mode+'_verification.json')
    if destination.exists(): raise FileExistsError('verification exists')
    result=globals()[args.mode]();write_json(destination,result);print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
