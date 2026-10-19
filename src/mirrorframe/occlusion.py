"""Freeze and run fixed-A target versus background occlusion diagnostics.

Usage: python -m mirrorframe.occlusion prepare|verify|smoke|evaluate.
Reads existing accepted boxes, original images and A weights; creates immutable
gray-mask PNGs and single-question raw outputs, never new training or labels.
"""
import argparse
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import random
import subprocess
import time

from .io import read_jsonl, write_jsonl, write_json, sha256, safe_image
from .identity_ablation import partition, MAIN, RESERVE, ORIGINAL
from .expansion_diagnostic import prompt, run_id
from .paired_diagnostic import parse

ROOT = Path('artifacts/occlusion_v1')
OLD = Path('artifacts/identity_ablation_v1')
RESOURCE = Path('/root/nas/spatialframe_tasks/identity-main')
GPU = 'GPU-72f3be6a-e5c2-ba94-bfd8-48a7658e21f2'
SEED = 20260920


def integer_box(box, size):
    """Outward-round a valid original-pixel box; reject rather than crop it."""
    if len(box) != 4 or not all(math.isfinite(v) for v in box):
        raise ValueError('invalid_geometry')
    x1,y1,x2,y2 = box; w,h = size
    if not (0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h):
        raise ValueError('out_of_bounds_or_empty_geometry')
    return [math.floor(x1),math.floor(y1),math.ceil(x2),math.ceil(y2)]


def intersects(a, b):
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def background_box(size, target, owner, identity):
    """Uniform deterministic choice over all valid integer top-left positions."""
    width,height = size; w,h = target[2]-target[0],target[3]-target[1]
    intervals=[]; total=0
    for y in range(height-h+1):
        forbidden=[]
        for b in (target,owner):
            if y < b[3] and y+h > b[1]:
                lo,hi=max(0,b[0]-w+1),min(width-w,b[2]-1)
                if lo<=hi: forbidden.append((lo,hi))
        cursor=0
        for lo,hi in sorted(forbidden)+[(width-w+1,width-w+1)]:
            if cursor < lo:
                intervals.append((y,cursor,lo-1));total+=lo-cursor
            cursor=max(cursor,hi+1)
    if not total:return None
    seed=int(hashlib.sha256(f'{SEED}:{identity}'.encode()).hexdigest(),16)
    choice=random.Random(seed).randrange(total)
    for y,lo,hi in intervals:
        n=hi-lo+1
        if choice<n:
            x=lo+choice;return [x,y,x+w,y+h]
        choice-=n
    raise AssertionError('position enumeration')


def render(image, box):
    """Replace only the half-open rectangle; no EXIF transpose or resizing."""
    result=image.convert('RGB').copy();result.paste((128,128,128),tuple(box));return result


def sources():
    return {n:sha256(Path(__file__).with_name(n)) for n in
            ('occlusion.py','identity_ablation.py','expansion_diagnostic.py','io.py','model.py','paired_diagnostic.py','provenance.py')}


def prepare():
    from PIL import Image
    import numpy as np
    if ROOT.exists():raise FileExistsError('preserve frozen preparation')
    sets=partition();old=json.loads((OLD/'protocol.json').read_text())
    training=json.loads((OLD/'training_A.json').read_text()); evaluation=json.loads((OLD/'evaluation_A.json').read_text())
    assert training['status']=='training_complete' and evaluation['status']=='complete'
    train_run=RESOURCE/training['path']; eval_run=RESOURCE/evaluation['path']
    for f,v in training['adapter_sha256'].items():assert sha256(train_run/f)==v,f
    config=json.loads((eval_run/'config.json').read_text())
    assert config['training']==training and config['protocol_sha256']==sha256(OLD/'protocol.json')
    for name,version in config['provenance']['packages'].items():
        assert importlib.metadata.version(name)==version,('environment changed',name)
    for name,value in config['provenance']['model_metadata_sha256'].items():
        assert sha256(Path(old['model'])/name)==value,('model metadata changed',name)
    assert sha256(eval_run/'predictions.jsonl')==evaluation['raw_sha256']==sha256(OLD/'results/predictions_A.jsonl')
    assert sha256(OLD/'eval_inputs.jsonl')==old['eval_sha256']
    for f,v in old['data_sha256'].items():assert sha256(f)==v
    assert json.loads((Path(old['model'])/'.spatialframe-download.json').read_text())==old['model_download']
    for f in old['provenance']['weight_files']:
        stat=(Path(old['model'])/f['name']).stat()
        assert stat.st_size==f['bytes'] and stat.st_mtime_ns==f['mtime_ns']
    for name in ('model.py','paired_diagnostic.py','expansion_diagnostic.py'):
        assert sources()[name]==old['source_sha256'][name],name
    old_inputs={r['sample_id']:r for r in read_jsonl(OLD/'eval_inputs.jsonl')}
    old_raw={r['sample_id']:r for r in read_jsonl(OLD/'results/predictions_A.jsonl')}
    assert set(old_inputs)==set(old_raw) and len(old_inputs)==306
    ROOT.mkdir(parents=True); (ROOT/'images').mkdir()
    geometries=[];items=[];smoke=[];smoke_pairs=0; pixel_checks=0
    for split,rows in sets.items():
        pairs={}
        for row in rows:pairs.setdefault(row['pair_id'],[]).append(row)
        for pid,members in sorted(pairs.items()):
            a=members[0]
            assert len(members)==2 and {r['frame'] for r in members}=={'body','screen'}
            assert all(all(r[k]==a[k] for k in ('image','source_group','target_box','owner_box')) for r in members)
            path=safe_image(ORIGINAL/'data/mirrorqa_dedup_v1/images',a['image'])
            with Image.open(path) as source: image=source.convert('RGB'); orientation=source.getexif().get(274)
            geometry=dict(pair_id=pid,source_group=a['source_group'],split=split,size=list(image.size),
                original=str(path),original_sha256=sha256(path),exif_orientation=orientation,evidence_verified=False)
            try:
                target=integer_box(a['target_box'],image.size);owner=integer_box(a['owner_box'],image.size)
                bg=background_box(image.size,target,owner,pid)
                geometry.update(target=target,owner=owner,background=bg,status='available' if bg else 'no_background',
                    mask_pixels=(target[2]-target[0])*(target[3]-target[1]))
            except ValueError as exc:geometry.update(status=str(exc))
            selected=split!='train' or (geometry['status']=='available' and smoke_pairs<2)
            geometry['views']={}
            if selected and geometry['status']=='available':
                original=np.asarray(image)
                for group,box in [('TARGET',target),('BACKGROUND',bg)]:
                    out=ROOT/'images'/f'{pid}_{group}.png';render(image,box).save(out)
                    with Image.open(out) as decoded:actual=np.asarray(decoded);assert decoded.size==image.size and decoded.mode=='RGB'
                    outside=np.ones(original.shape[:2],dtype=bool);outside[box[1]:box[3],box[0]:box[2]]=False
                    assert np.array_equal(actual[outside],original[outside]) and (actual[~outside]==128).all()
                    geometry['views'][group]=dict(path=str(out.resolve()),sha256=sha256(out));pixel_checks+=1
            geometries.append(geometry)
            if split=='train' and not (selected and geometry['status']=='available'):continue
            if split=='train':smoke_pairs+=1
            for row in sorted(members,key=lambda r:r['sample_id']):
                instruction=prompt(dict(question=row['question']),'C0')
                entry=dict(sample_id=row['sample_id'],pair_id=pid,split=split,question=row['question'],prompt=instruction,
                    prompt_sha256=hashlib.sha256(instruction.encode()).hexdigest(),original=str(path),
                    original_sha256=geometry['original_sha256'],status=geometry['status'],views=geometry['views'])
                if split!='train':
                    prev=old_inputs[row['sample_id']]; raw=old_raw[row['sample_id']]
                    assert prev['image']==str(path) and prev['image_sha256']==entry['original_sha256']
                    assert prev['prompt']==instruction and prev['prompt_sha256']==entry['prompt_sha256']
                    assert raw['model_input']==dict(question=row['question'],observations={})
                    assert raw['image_sha256']==entry['original_sha256'] and raw['prompt_sha256']==entry['prompt_sha256']
                    items.append(entry)
                else:smoke.append(entry)
    assert len(items)==306 and len(smoke)==4
    write_jsonl(ROOT/'geometry.jsonl',geometries);write_jsonl(ROOT/'eval_inputs.jsonl',items);write_jsonl(ROOT/'smoke_inputs.jsonl',smoke)
    protocol=dict(name='occlusion_v1',frozen_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),seed=SEED,
        model=old['model'],model_download=old['model_download'],model_weight_metadata=old['provenance']['weight_files'],
        adapter=str(train_run/'adapter'),adapter_sha256={str(train_run/f):v for f,v in training['adapter_sha256'].items()},
        gpu_uuid=GPU,max_pixels=old['max_pixels'],max_new_tokens=old['max_new_tokens'],do_sample=False,
        fill=[128,128,128],box_rule='outward integer rounding; reject out-of-bounds; half-open; original decoded pixels, no EXIF transpose',
        background_rule='uniform over all integer placements outside rounded target and owner, pair-id SHA256 plus seed; same box for body/screen',
        primary='BACKGROUND accuracy minus TARGET accuracy on predetermined matched available subset; source_group bootstrap2000 seed20260920',
        unavailable='no predictions or C0 fallback for either mask condition; report full coverage and matched denominators separately',
        scope='historically exposed assisted development data; annotation-assisted off-line intervention, not deployment or binding proof',
        evidence_verified=False,source_sha256=sources(),source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        inputs_sha256={str(f):sha256(f) for f in [MAIN,RESERVE,ROOT/'geometry.jsonl',ROOT/'eval_inputs.jsonl',ROOT/'smoke_inputs.jsonl',OLD/'protocol.json',OLD/'training_A.json',OLD/'evaluation_A.json',OLD/'results/predictions_A.jsonl']},
        baseline_run=str(eval_run),baseline_config_sha256=sha256(eval_run/'config.json'),pixel_integrity_checks=pixel_checks)
    write_json(ROOT/'protocol.json',protocol)
    print(json.dumps(dict(eval_questions=306,matched=sum(r['status']=='available' for r in items),pixel_checks=pixel_checks)))


def verify():
    p=json.loads((ROOT/'protocol.json').read_text())
    assert p['source_sha256']==sources()
    for f,v in p['inputs_sha256'].items():assert sha256(f)==v,f
    for f,v in p['adapter_sha256'].items():assert sha256(f)==v,f
    assert sha256(Path(p['baseline_run'])/'config.json')==p['baseline_config_sha256']
    for item in read_jsonl(ROOT/'geometry.jsonl'):
        assert sha256(item['original'])==item['original_sha256']
        for view in item['views'].values():assert sha256(view['path'])==view['sha256']
    return p


def gpu():
    raw=subprocess.check_output(['nvidia-smi','--query-gpu=uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
    row=next(r.split(', ') for r in raw.strip().splitlines() if r.startswith(GPU))
    if int(row[1])>=1000 or int(row[2])>=10:raise RuntimeError('assigned GPU unavailable; no waiter')
    os.environ['CUDA_VISIBLE_DEVICES']=GPU
    return dict(uuid=GPU,before_load=raw)


def evaluate(smoke=False):
    p=verify();tag='smoke' if smoke else 'evaluation';index=ROOT/f'{tag}.json'
    if index.exists():raise FileExistsError('preserve previous attempt; no implicit resume')
    if not smoke:assert json.loads((ROOT/'smoke.json').read_text())['status']=='complete'
    output=Path('artifacts/runs')/run_id('occlusion_'+tag);output.mkdir(parents=True)
    write_json(index,dict(path=str(output),status='starting',pid=os.getpid()))
    try:
        write_json(output/'gpu.json',gpu())
        from .provenance import snapshot
        write_json(output/'config.json',dict(protocol_sha256=sha256(ROOT/'protocol.json'),protocol=p,smoke=smoke,provenance=snapshot(output,p['model'])))
        import torch
        from transformers import set_seed
        from .model import HFPolicy
        set_seed(SEED);torch.set_num_threads(4)
        policy=HFPolicy(p['model'],max_new_tokens=p['max_new_tokens'],max_pixels=p['max_pixels'],adapter=p['adapter'])
        items=read_jsonl(ROOT/('smoke_inputs.jsonl' if smoke else 'eval_inputs.jsonl'));count=0
        baseline={r['sample_id']:r for r in read_jsonl(OLD/'results/predictions_A.jsonl')}
        with (output/'predictions.jsonl').open('x') as stream:
            for item in items:
                if item['status']!='available':continue
                groups=['C0','TARGET','BACKGROUND'] if smoke else ['TARGET','BACKGROUND']
                for group in groups:
                    view=dict(path=item['original'],sha256=item['original_sha256']) if group=='C0' else item['views'][group]
                    torch.cuda.reset_peak_memory_stats();raw=policy.generate([view['path']],item['prompt']);answer,reason=parse(raw['text'])
                    if not smoke:
                        for key in ('input_tokens','visual_tokens'):assert raw[key]==baseline[item['sample_id']]['raw'][key]
                    record=dict(sample_id=item['sample_id'],split=item['split'],group=group,
                        model_input=dict(question=item['question'],observations={}),image_path=view['path'],image_sha256=view['sha256'],
                        prompt_sha256=item['prompt_sha256'],raw=raw,semantic_answer=answer,reason=reason)
                    stream.write(json.dumps(record,ensure_ascii=False)+'\n');stream.flush();count+=1
                    write_json(output/'status.json',dict(status='inference',records=count))
                    if count%20==0:print(count,flush=True)
        result=dict(path=str(output),status='complete',records=count,raw_sha256=sha256(output/'predictions.jsonl'),pid=os.getpid())
        write_json(output/'status.json',result);write_json(index,result);print(json.dumps(result),flush=True)
    except Exception as exc:
        result=dict(path=str(output),status='failed',error=repr(exc),pid=os.getpid());write_json(output/'status.json',result);write_json(index,result);raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=['prepare','verify','smoke','evaluate']);args=parser.parse_args()
    if args.action=='prepare':prepare()
    elif args.action=='verify':verify();print('verified')
    else:evaluate(args.action=='smoke')
