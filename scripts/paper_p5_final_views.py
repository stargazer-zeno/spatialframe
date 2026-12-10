"""Build P5 blind views, collect foot observations, or score marked/cropped images.

Usage: RUN prepare|pose|score. Inputs are frozen public questions, genuine tool
receipts and frozen adapters. Each model's output is independently hash sealed.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

from PIL import Image
from eval_native_tool_val import bounds
from mirrorframe.io import sha256
from mirrorframe.pipeline_full import digest
from native_answer_rl import forward
from paper_p4_sft import idle
from paper_p5_final_run import COLLECTION, ROOT, bound_inputs
from paper_p5_sources import load, store
from score_native_gain_gate import rotations


def prepare(run):
    _, corpus = bound_inputs()
    public = {r['id']:r for rows in corpus.values() for r in rows}
    pool = run/'tools'
    items = load(run/'inputs.json')
    if len(items)!=len(public) or {r['id'] for r in items}!=set(public):
        raise ValueError('public denominator')
    for item in items:
        key = item['id']
        if any(item[k]!=v for k,v in public[key].items()):
            raise ValueError('public projection')
        record = pool/'results'/(key+'.json')
        receipt = load(record)
        obs = receipt['observation']
        if receipt['id']!=key or obs['status'] not in ('ok','unavailable'):
            raise ValueError('unbound observation')
        path = crop = mark_hash = None
        if obs['status']=='ok':
            path = obs['image']
            mark_hash = sha256(path)
            if mark_hash!=obs['proposed_image_sha256']:
                raise ValueError('marked image hash')
            with Image.open(item['image']) as image:
                crop = bounds(item,obs,pool,image.size)
        item.update(tool_record=str(record),tool_record_sha256=sha256(record),crop=crop,
                    observation=path,marked_sha256=mark_hash,failure=obs.get('failure'))
    store(run/'items.json',items)
    store(run/'view_binding.json',dict(items=sha256(run/'items.json'),release=sha256(run/'protocol.json')))


def pose(run, items):
    sys.path.append(str(ROOT.parent/'visual-agent-rl-v1/scripts'))
    import animal_pose_development as p
    folder = run/'blind_pose'
    cfg = p.pilot.checked_config()
    p.HISTORY = run/'tools'
    api = p.core.Api(cfg,folder)
    def observe(item):
        eligible = p.eligible(item)
        box, reason, files = p.history_box(item,item['image_sha256'],cfg,folder) if eligible else (None,'inapplicable_public_options',{})
        row = dict(item,question_sha256=digest(item['question']),target_request=eligible,
                   target_status=reason,tool_files=files,box=box)
        response = None
        if box is not None:
            row['transport'] = p.transport_image(item['image'],folder/'transport')[0]
            row['transport_sha256'] = sha256(row['transport'])
            response = p.ground(row,cfg,api)
        return dict(p.feature(row,response),stage='p5')
    with ThreadPoolExecutor(max_workers=4) as pool:
        result = list(pool.map(observe,items))
    if api.stop.is_set():
        raise RuntimeError('pose API circuit open')
    store(run/'evidence.json',result)
    store(run/'evidence_seal.json',dict(rows=sha256(run/'evidence.json'),inputs=sha256(run/'items.json')))


def score(run, items):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor
    gpu,_ = idle()
    plan = load(COLLECTION/'method_freeze.json')
    for size in ('4B','9B'):
        model_path = Path('/root/nas/model')/('Qwen3.5-'+size)
        proc = AutoProcessor.from_pretrained(model_path,local_files_only=True)
        proc.image_processor.max_pixels = proc.image_processor.size['longest_edge'] = 262144
        for seed in plan['sft_seeds']:
            paths = [Path(p) for p in plan['assets'] if p.endswith(f'/{seed}/adapter/adapter_model.safetensors')
                     and ('p4_9b_' in p)==(size=='9B')]
            adapter, = paths
            if sha256(adapter)!=plan['assets'][str(adapter)]:
                raise ValueError('adapter hash')
            out = run/'views'/size/str(seed)
            out.mkdir(parents=True)
            model = PeftModel.from_pretrained(AutoModelForImageTextToText.from_pretrained(model_path,
                    dtype=torch.bfloat16,device_map={'':0},local_files_only=True,attn_implementation='sdpa'),
                    adapter.parent,is_trainable=False).eval()
            with torch.inference_mode(),(out/'scores.jsonl').open('x',buffering=1) as stream:
                for row in items:
                    scores = {}
                    if row['observation']:
                        with Image.open(row['image']) as image:
                            full = [0,0,*image.size]
                        views = {'marked':row['observation']}
                        if row['crop']!=full:
                            views['crop'] = row['image']
                        for name,path in views.items():
                            scores[name] = [forward(model,proc,dict(row,image=path,options=opts)).tolist()
                                            for _,_,opts in rotations(row['options'])]
                    stream.write(json.dumps(dict(id=row['id'],scores=scores))+'\n')
            store(out/'seal.json',dict(rows=sha256(out/'scores.jsonl'),inputs=sha256(run/'items.json'),
                                       gpu=gpu,adapter=sha256(adapter)))
            del model
            torch.cuda.empty_cache()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    parser.add_argument('stage',choices=('prepare','pose','score'))
    args = parser.parse_args()
    run = args.run.resolve()
    if args.stage=='prepare':
        prepare(run)
    else:
        if sha256(run/'items.json')!=load(run/'view_binding.json')['items']:
            raise ValueError('changed view inputs')
        (pose if args.stage=='pose' else score)(run,load(run/'items.json'))
