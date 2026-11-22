"""Freeze the released policies, infer official original/rotated options and score only complete submissions.

Usage: native_official_endpoint.py RUN stage. Separate workers reuse verified model and tool
interfaces. The grader alone reads test answers. All outputs go to a fresh versioned run.
"""
import argparse
import csv
import json
import re
from pathlib import Path
from collections import Counter, defaultdict

import numpy as np
from PIL import Image
from annotation.native_official import rotated, score
from native_answer_rl import DATA, INIT, SEEDS, bounds, forward, model_and_processor, native_tool, normalized_entropy, read, tools_stage
from native_human_pose_policy import answer
from mirrorframe.io import read_jsonl, sha256, write_json, write_jsonl

HEADS = Path('reports/native_human_pose_rl_v1/heads.json')
MODELS = Path('reports/native_answer_rl_v1/audit.json')
SUPERVISION = Path('data/annotations/native_final_review_v2')
FAMILY = Path('data/mirrorqa_dedup_v1/dedup_decisions.csv')


def freeze(run):
    run.mkdir(parents=True, exist_ok=False)
    held = read(SUPERVISION/'manifest.json')['evaluation']
    models = read(MODELS)['models']
    paths = [HEADS, FAMILY, DATA/'sources.jsonl', SUPERVISION/'sources.jsonl', Path(__file__), INIT/'adapter_model.safetensors']
    for seed in SEEDS:
        for arm in ('RL','SFT'):
            entry = models[f'{arm}_{seed}']
            p = Path(entry['path'])
            assert sha256(p)==entry['sha256']
            paths.append(p)
    protocol = read(Path('reports/native_tool_val_v1/protocol.json'))
    write_json(run/'protocol.json', dict(model=protocol['model'],base_url=protocol['base_url'],threshold=.75,
        bound={str(p):sha256(p) for p in paths}, held=held, denominator=1107, seeds=SEEDS,
        primary='original order, mean across paired animal seeds; RL vs Init and matched supervision',
        circular='all rotations correct; same original-order route and pixels; same policy',
        arms='D raw SFT; Init routed SFT; RL human pose head + animal RL; CE matched pose head + animal SFT',
        failures='genuine unavailable falls back to raw view; systemic transport outage stops evaluation',
        training='reuse released weights without refitting or adding validation to training'))
    assert sha256(DATA/'test_inputs.jsonl')==held['test_inputs.jsonl']


def direct(run):
    import torch
    sources=read_jsonl(DATA/'sources.jsonl')
    test={r['id']:r for r in sources if r['split']=='test'}
    earlier=read_jsonl(SUPERVISION/'sources.jsonl')+[r for r in sources if r['split']=='val']
    for field in ('source_group','image_sha256','id'):
        assert not {r[field] for r in earlier} & {r[field] for r in test.values()}
    with FAMILY.open() as stream:
        families={r['image']:r for r in csv.DictReader(stream)}
    t=native_tool()
    model,proc=model_and_processor(INIT)
    inputs=read_jsonl(DATA/'test_inputs.jsonl')
    assert {r['id'] for r in inputs}==test.keys() and len(inputs)==len(test)==1107
    with torch.inference_mode(), (run/'raw.jsonl').open('x') as raw, (run/'routes.jsonl').open('x') as routes:
        for row in inputs:
            key=row['id']
            meta=families[Path(row['image']).name]
            digest=sha256(row['image'])
            assert digest==test[key]['image_sha256']==meta['sha256']
            cat='human' if meta['family']=='human2' else 'animal'
            match=re.search(r'\b(hand|foot|arm|leg|knee|wrist|shoulder|elbow|ankle|eye|ear)\b',row['question'],re.I)
            part=match[1].lower() if match else None
            route='animal' if cat=='animal' else 'face_pixel_api' if part in ('eye','ear') else 'limb_v3' if part in t.QUERIES else 'unsupported'
            for shift in range(len(row['options'])):
                opts=rotated(row['options'],shift)
                logits=forward(model,proc,dict(row,options=opts)).tolist()
                print(json.dumps(dict(id=key,shift=shift,logits=logits,prediction=pick(logits))),file=raw,flush=True)
                if shift==0:
                    entropy=normalized_entropy(logits)
                    print(json.dumps(dict(row,category=cat,image_sha256=digest,part=part,route=route,entropy=entropy,requested=entropy>=.75)),file=routes,flush=True)
    write_jsonl(run/'packet.jsonl',[r for r in read_jsonl(run/'routes.jsonl') if r['requested']])


def pick(logits):
    return 'ABCD'[logits.index(max(logits))]


def selected_view(run,row):
    used=False
    view=row.copy()
    tool={}
    if row['requested']:
        obs=read(run/'results'/(row['id']+'.json'))['observation']
        if obs.get('status')=='ok':
            assert sha256(obs['image'])==obs['proposed_image_sha256']
            with Image.open(row['image']) as im:
                crop=bounds(row,obs,run,im.size)
            view.update(image=obs['image'],crop=crop)
            tool=obs.get('tool') or {}
            used=True
    return dict(view,used=used),tool


def infer(run,name):
    import torch
    init=name=='Init'
    adapter=INIT if init else Path(read(MODELS)['models'][name]['path']).parent
    model,proc=model_and_processor(adapter)
    heads=read(HEADS)
    direct={(r['id'],r['shift']):r for r in read_jsonl(run/'raw.jsonl')}
    with torch.inference_mode(), (run/(name+'.jsonl')).open('x') as log:
        for row in read_jsonl(run/'routes.jsonl'):
            human=row['category']=='human'
            if human and not init:
                continue
            view,tool=selected_view(run,row)
            for shift in range(len(row['options'])):
                opts=rotated(row['options'],shift)
                x=dict(view,options=opts)
                logits=direct[row['id'],shift]['logits'] if init and not view['used'] else forward(model,proc,x).tolist()
                rec=dict(id=row['id'],shift=shift,logits=logits,prediction=pick(logits),used=view['used'])
                if human:
                    for arm,w in heads.items():
                        rec[arm]=answer(w,dict(x,reference=logits),row,tool)
                print(json.dumps(rec),file=log,flush=True)


def grade(run):
    indices=lambda name:{(r['id'],r['shift']):r for r in read_jsonl(run/(name+'.jsonl'))}
    raw=indices('raw')
    init=indices('Init')
    routes=read_jsonl(run/'routes.jsonl')
    keys={(r['id'],s) for r in routes for s in range(len(r['options']))}
    assert len(routes)==1107 and keys==raw.keys()==init.keys()
    humans={r['id'] for r in routes if r['category']=='human'}
    arms={'D':raw,'Init':init}
    for seed in SEEDS:
        for arm,source in [('RL','RL'),('CE','SFT')]:
            name=f'{source}_{seed}'
            animal=indices(name)
            assert animal.keys()=={k for k in keys if k[0] not in humans}
            arms[f'{arm}_{seed}']={k:(dict(init[k],prediction=init[k][arm]) if k[0] in humans else animal[k]) for k in raw}
    assert sha256(DATA/'test_gold.jsonl')==read(run/'protocol.json')['held']['test_gold.jsonl']
    gold=read_jsonl(DATA/'test_gold.jsonl')
    results={}
    for mode,rows in arms.items():
        results[mode]={m:score(gold,[r for r in rows.values() if circular or not r['shift']],circular=circular)
                       for m,circular in [('original',False),('circular',True)]}
    write_json(run/'metrics.json',results)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    parser.add_argument('stage')
    args=parser.parse_args()
    run=args.run.resolve()
    stage=args.stage
    if stage=='freeze':freeze(run)
    else:
        protocol=read(run/'protocol.json')
        assert all(sha256(p)==h for p,h in protocol['bound'].items())
        if stage=='direct':direct(run)
        elif stage in ('candidates','api'):tools_stage(run,stage)
        elif stage=='grade':grade(run)
        else:infer(run,stage)
