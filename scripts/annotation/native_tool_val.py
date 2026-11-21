"""Prepare and run English original-question validation tools. Usage: native_tool_val.py RUN prepare|candidates|api.

Reads public images, questions and benchmark domain. Produces real candidate geometry,
audited anonymous overlays and an independent animal API answer control in RUN.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import subprocess

from PIL import Image
from mirrorframe import pipeline_full as core
from mirrorframe.io import read_jsonl, sha256
from mirrorframe.overlay_diagnostic import free_gpus
from mirrorframe.tool_recovery_v5 import CandidateLocator, QUERIES, contact_sheet
import repair_full_annotations as repair
import run_full_human_tool_repairs as human

DATA = Path('data/annotations/native_official_v3')
BASELINE = Path('reports/native_sft_val_v1')
RESOURCE = Path('artifacts/visual_assistance_prep_v1/resource_map.json')
DIRECT = 'Answer the original multiple-choice question from the original image. Return JSON {"prediction":"one of the supplied option letters"}.'


def read(p):
    return json.loads(Path(p).read_text())


def prepare(run):
    cfg = core.load_config(core.ENV)
    inputs = DATA/'val_inputs.jsonl'
    assert sha256(inputs) == read(BASELINE/'protocol.json')['evaluation'][inputs.name]
    assert sha256(BASELINE/'sft.jsonl') == read(BASELINE/'paired.json')['hashes']['sft.jsonl']
    images = {r['id']:r['image_sha256'] for r in read_jsonl(DATA/'sources.jsonl') if r['split']=='val'}
    # Only the public task family is exported for dispatch. No answer enters any worker.
    families = {r['id']:r['family'] for r in read_jsonl(DATA/'val_gold.jsonl')}
    packet = []
    for row in read_jsonl(inputs):
        ident = row['id']
        category = 'human' if families[ident]=='human2' else 'animal'
        match = re.search(r'\b(hand|foot|arm|leg|knee|wrist|shoulder|elbow|ankle|eye|ear)\b',row['question'],re.I)
        part = match[1].lower() if match else None
        route = 'animal' if category=='animal' else 'face_pixel_api' if part in ('eye','ear') else 'limb_v3' if part in QUERIES else 'unsupported'
        assert sha256(row['image']) == images[ident]
        packet.append(dict(row,category=category,image_sha256=images[ident],route=route,part=part))
    assert len(packet)==len(images)==556
    run.mkdir(parents=True)
    core.jsonl(run/'packet.jsonl',packet)
    core.atom(run/'protocol.json',dict(thresholds=[.25,.5,.75],selection='max correct then fewest requests then highest threshold',
              entropy='natural-log softmax entropy divided by log(option count)',crop='union of owner and target/evidence; 15% context',
              packet_sha256=sha256(run/'packet.jsonl'),direct_sha256=sha256(BASELINE/'sft.jsonl'),model=cfg['VLM_MODEL'],
              base_url=cfg['VLM_BASE_URL'],source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
              routes=Counter(r['route'] for r in packet),runner_sha256=sha256(Path(__file__)),
              resources=read(RESOURCE),animal_control_prompt=DIRECT,workers=4))


def candidates(run,packet):
    free,_ = free_gpus()
    apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid','--format=csv,noheader'],text=True).splitlines()
    gpu=next((u for _,u in free if u not in apps),None)
    if not gpu: raise RuntimeError('No free GPU')
    os.environ['CUDA_VISIBLE_DEVICES']=gpu
    res=read(RESOURCE)
    assert sha256(res['pose']['path'])==res['pose']['sha256']
    locator=CandidateLocator(res['grounding'],res['pose']['path'],device='cuda:0')
    for row in packet:
        if row['route']!='limb_v3':continue
        dest=run/'human_candidates'/(row['id']+'.json')
        if dest.exists():continue
        kind=row['part']
        with Image.open(row['image']) as im:
            im=im.convert('RGB')
            rec=locator.candidates(im,kind,'hip' if kind in ('foot','leg','ankle','knee') else 'shoulder')
            sheet=dest.with_suffix('.jpg')
            sheet.parent.mkdir(parents=True,exist_ok=True)
            contact_sheet(im,rec,sheet)
        core.atom(dest,dict(status='complete',image_sha256=row['image_sha256'],public_question=row['question'],
                            sheet=str(sheet),sheet_sha256=sha256(sheet),record=rec))


class CachedTransport(repair.TransportApi):
    """Reuse only byte-identical requests to the same endpoint and model."""
    def call(self,key,stage,packet,prompt,images=None,text=None):
        target=self.run/'items'/key/(stage+'.json')
        if stage in ('pixel_geometry','pixel_audit') and not target.exists():
            old_id='mq_'+packet['image_sha256'][:20]
            files=sorted(Path('artifacts/runs').glob('20261117*full_repair*/items/'+old_id+'/'+stage+'.json'))
            if files:
                transported=[repair.transport_image(p,self.run/'transport_images')[0] for p in (images or [packet['image']])]
                binding=core.digest(dict(text=text,prompt=prompt,images=[sha256(p) for p in transported],
                                    model=self.config['VLM_MODEL'],base_url=self.config['VLM_BASE_URL']))
                for f in files:
                    r=read(f)
                    if r.get('binding')==binding and r.get('status')=='ok':
                        core.atom(target,dict(r,reused=str(f),reused_sha256=sha256(f)))
                        break
        return super().call(key,stage,packet,prompt,images,text)


def observations(run,packet):
    cfg=core.load_config(core.ENV)
    protocol=read(run/'protocol.json')
    assert (cfg['VLM_MODEL'],cfg['VLM_BASE_URL'])==(protocol['model'],protocol['base_url'])
    api=CachedTransport(cfg,run)
    def work(row):
        if api.stop.is_set():return
        key=row['id']
        dest=run/'results'/(key+'.json')
        if dest.exists():return
        route=row['route']
        if route=='animal':
            rec=repair.tool(api,row)
            api.call(key,'animal_direct',row,DIRECT,text='\n'.join([row['question'],*row['options']]))
        elif route=='face_pixel_api':
            rec=human.process(api,row,run,{})
        elif route=='limb_v3':
            cp=run/'human_candidates'/(key+'.json')
            if not read(cp)['record']['candidates']:
                rec=dict(status='unavailable',failure='no_detector_candidates')
            else:
                rec=human.process(api,row,run,{str(cp):sha256(cp)})
                if rec.get('view',{}).get('fallback'):
                    rec.update(status='unavailable',failure='render_fallback')
        else:rec=dict(status='unavailable',failure='unsupported_referent')
        core.atom(dest,dict(id=key,route=route,observation=rec))
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(work,packet))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('run',type=Path)
    p.add_argument('stage',choices=['prepare','candidates','api'])
    args=p.parse_args()
    run=args.run.resolve()
    if args.stage=='prepare':prepare(run)
    else:
        cfg=read(run/'protocol.json')
        assert cfg['packet_sha256']==sha256(run/'packet.jsonl') and cfg['runner_sha256']==sha256(Path(__file__))
        with core.exclusive(run):
            (candidates if args.stage=='candidates' else observations)(run,read_jsonl(run/'packet.jsonl'))
