"""Versioned six-condition evaluation of newly accepted expansion dev sources.

Usage: python -m mirrorframe.expansion_diagnostic preflight|prepare|run --help.
Inputs local pinned models and accepted v3 evaluation pairs; prepares answer-free requests,
runs CPU detection/pose then single-GPU answer inference, and preserves failures.
No checkpoints/resume, no annotation-derived automatic-tool outputs.
"""
import argparse
import gc
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import time
import uuid

from PIL import Image
from .io import read_jsonl, write_json, sha256, safe_image
from .paired_diagnostic import IMAGES, CONFIG, select, parse, model_input
from .overlay_diagnostic import render, free_gpus, prompt as old_prompt
from .pose_diagnostic import prompt as pose_prompt
from .provenance import snapshot
from .fixed_tools import AutomaticLocator, RULES

ROOT=Path('artifacts/expansion_eval_v1')
DATA=Path('data/annotations/assisted_reviewed_v3/evaluation_pairs.jsonl')
VIEWS=Path('artifacts/tool_views/expansion_eval_v1')
GROUPS=('A','V0','VD','C0','CR','CT')
GROUNDING=Path('/root/nas/model/grounding-dino-tiny-a2bb814d')
POSE_MANIFEST=Path('/root/nas/model/rtmw_pose_manifest.json')


def prompt(row, group):
    allowed=dict(question=row['question'])
    if group in ('A','V0','VD'):
        return old_prompt(allowed, group)
    if group in ('C0','CR','CT'):
        return pose_prompt(allowed,'C')
    raise ValueError('unknown group')


def hashes():
    names=('expansion_diagnostic.py','fixed_tools.py','fixed_tool_diagnostic.py','overlay_diagnostic.py',
           'pose_diagnostic.py','paired_diagnostic.py','model.py','io.py','geometry.py','provenance.py')
    return {n:sha256(Path(__file__).with_name(n)) for n in names}


def versions():
    return {n:importlib.metadata.version(n) for n in ('rtmlib','onnxruntime','opencv-python',
        'opencv-contrib-python','opencv-python-headless','numpy','torch','torchvision','transformers','Pillow')}


def run_id(kind):
    return time.strftime('%Y%m%dT%H%M%SZ',time.gmtime())+'_'+re.sub(r'[^a-zA-Z0-9_-]','-',socket.gethostname())+'_'+kind+'_'+uuid.uuid4().hex[:8]


def preflight():
    output=Path('artifacts/runs')/run_id('expansion_train')
    output.mkdir(parents=True)
    pose=json.loads(POSE_MANIFEST.read_text())
    model=AutomaticLocator(GROUNDING,pose['path'])
    records=[]
    for row in select(read_jsonl(DATA),'smoke'):
        image=safe_image(IMAGES,row['image'])
        with Image.open(image) as im:
            result=model(im.convert('RGB'),row['question'])
        result.update(sample_id=row['sample_id'],question=row['question'],image_sha256=sha256(image))
        records.append(result)
        print(row['sample_id'],result['status'],result.get('error'),flush=True)
    write_json(output/'preflight.json',dict(records=records,rules=RULES,packages=versions(),source_sha256=hashes()))
    ROOT.mkdir(exist_ok=True,parents=True)
    if (ROOT/'train_preflight.json').exists():
        raise FileExistsError('preflight index already exists; preserve old attempt')
    write_json(ROOT/'train_preflight.json',dict(path=str(output),records=records,
        packages=versions(),source_sha256=hashes(),scope='Four train questions only; no tuning on dev'))


def prepare(model_path):
    if (ROOT/'protocol.json').exists():
        raise FileExistsError('frozen protocol exists')
    pre=json.loads((ROOT/'train_preflight.json').read_text())
    if any(any(c.get('status')=='error' for c in r['calls']) for r in pre['records']):
        raise ValueError('backend exception during train preflight')
    if not any(r['status']=='ok' for r in pre['records']):
        raise ValueError('no complete train observation; inspect before freezing')
    if pre['source_sha256']!=hashes():
        raise ValueError('code changed since train preflight')
    VIEWS.mkdir(parents=True,exist_ok=False)
    rows=read_jsonl(DATA)
    items={}
    for split in ('smoke','dev'):
        for r in select(rows,split):
            original=safe_image(IMAGES,r['image'])
            reviewed=VIEWS/(r['sample_id']+'_review.png')
            render(original,model_input(r,'D')['observations'],reviewed)
            items[r['sample_id']]=dict(sample_id=r['sample_id'],question=r['question'],split=split,
                image=str(original),image_sha256=sha256(original),review_image=str(reviewed),review_sha256=sha256(reviewed),
                prompt_sha256={g:hashlib.sha256(prompt(r,g).encode()).hexdigest() for g in GROUPS})
    write_json(ROOT/'inputs.json',items)
    parent=json.loads(Path('artifacts/fixed_tool_v1/protocol.json').read_text())
    from .fixed_tool_diagnostic import hashes as frozen_hashes
    if frozen_hashes()!=parent['source_sha256'] or versions()!=parent['packages']:
        raise ValueError('frozen method or environment differs')
    for name,expected in parent['tool_weight_stats'].items():
        p=Path(name)
        if dict(bytes=p.stat().st_size,mtime_ns=p.stat().st_mtime_ns)!=expected:raise ValueError('tool weights changed')
    gd=parent['grounding_manifest'];pose=parent['pose_manifest']
    weight_files=[Path(p) for p in parent['tool_weight_stats']]
    protocol=dict(CONFIG,protocol='expansion_eval_v1',frozen_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
        data=str(DATA),data_sha256=sha256(DATA),input_sha256=sha256(ROOT/'inputs.json'),source_sha256=hashes(),
        groups=list(GROUPS),rules=RULES,model=str(Path(model_path).resolve()),
        model_download=json.loads((Path(model_path)/'.spatialframe-download.json').read_text()),
        grounding_path=str(GROUNDING),grounding_manifest=gd,pose_manifest=pose,packages=versions(),
        tool_weight_stats={str(p):dict(bytes=p.stat().st_size,mtime_ns=p.stat().st_mtime_ns) for p in weight_files},
        preflight_sha256=sha256(ROOT/'train_preflight.json'),
        comparisons=[['A','CT'],['V0','VD'],['VD','CR'],['C0','CR'],['C0','CT'],['CR','CT']],
        controls='A original; V0/VD old clear prompt; C0/CR/CT identical pose-C prompt with original/reviewed/automatic images',
        automatic='Only PIL pixels and current question enter AutomaticLocator; no gold/paired answers/filenames/reviewed geometry',
        calculator='Screen only, separate reviewed and automatic coordinate arithmetic; body not applicable',
        smoke_gate='Inference exceptions stop dev; formatting failures retained; tool unavailable uses original image',
        selection='same 4 parent train smoke; 96 questions from 48 newly accepted dev sources; no resume or post-freeze tuning',
        parent_protocol_sha256=sha256('artifacts/fixed_tool_v1/protocol.json'), scope='Assisted v3 expansion; prior corpus exposure retained; no independent final or training')
    write_json(ROOT/'protocol.json',protocol)
    print(json.dumps(dict(frozen=True,inputs=len(items),protocol_sha256=sha256(ROOT/'protocol.json'))))


def verify():
    protocol=json.loads((ROOT/'protocol.json').read_text())
    if protocol['source_sha256']!=hashes() or protocol['packages']!=versions():
        raise ValueError('code or environment changed after freeze')
    if protocol['data_sha256']!=sha256(DATA) or protocol['input_sha256']!=sha256(ROOT/'inputs.json'):
        raise ValueError('data or inputs changed')
    for file, expected in protocol['tool_weight_stats'].items():
        stat=Path(file).stat()
        if dict(bytes=stat.st_size,mtime_ns=stat.st_mtime_ns)!=expected:
            raise ValueError('tool weights changed')
    if json.loads((Path(protocol['model'])/'.spatialframe-download.json').read_text())!=protocol['model_download']:
        raise ValueError('answer model manifest changed')
    for r in json.loads((ROOT/'inputs.json').read_text()).values():
        if sha256(r['image'])!=r['image_sha256'] or sha256(r['review_image'])!=r['review_sha256']:
            raise ValueError('image changed')
        if any(hashlib.sha256(prompt(r,g).encode()).hexdigest()!=r['prompt_sha256'][g] for g in GROUPS):
            raise ValueError('prompt changed')
    return protocol


def run(wait_seconds):
    protocol=verify()
    output=Path('artifacts/runs')/run_id('expansion_eval')
    output.mkdir(parents=True)
    write_json(ROOT/'execution.json',dict(path=str(output),status='running_tools'))
    items=json.loads((ROOT/'inputs.json').read_text())
    write_json(output/'config.json',dict(protocol=protocol,protocol_sha256=sha256(ROOT/'protocol.json'),
        source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        provenance=snapshot(output,protocol['model'])))
    status=dict(status='running_tools')
    try:
        locator=AutomaticLocator(protocol['grounding_path'],protocol['pose_manifest']['path'])
        tools={}
        with (output/'tools.jsonl').open('x') as stream:
            for r in items.values():
                with Image.open(r['image']) as im:
                    observation=locator(im.convert('RGB'),r['question'])
                observation.update(sample_id=r['sample_id'],image_sha256=r['image_sha256'])
                image=output/(r['sample_id']+'_tool.png')
                render(r['image'],observation['observations'],image)
                # Failure fallback is the exact original file, not a reencoded PNG.
                observation['view_path']=str(image) if observation['status']=='ok' else r['image']
                observation['view_sha256']=sha256(observation['view_path'])
                stream.write(json.dumps(observation,ensure_ascii=False,allow_nan=False)+'\n');stream.flush()
                tools[r['sample_id']]=observation
                status=dict(status='running_tools',records=len(tools),last_sample=r['sample_id'])
                write_json(output/'status.json',status)
                print('TOOL',len(tools),observation['status'],flush=True)
        del locator;gc.collect()
        began=time.monotonic()
        while True:
            available,raw=free_gpus()
            if available:
                break
            if time.monotonic()-began>=min(60,wait_seconds):
                raise RuntimeError('GPU wait timeout; preserve tool records; no background waiter')
            time.sleep(min(10,max(0,min(60,wait_seconds)-(time.monotonic()-began))))
        gpu,gpu_uuid=available[0]
        os.environ['CUDA_VISIBLE_DEVICES']=gpu_uuid
        import torch
        from .model import HFPolicy
        torch.manual_seed(CONFIG['seed'])
        write_json(output/'gpu.json',dict(index=gpu,uuid=gpu_uuid,before_load=raw))
        policy=HFPolicy(protocol['model'],max_new_tokens=protocol['max_new_tokens'],max_pixels=protocol['max_pixels'])
        for split in ('smoke','dev'):
            rows=[r for r in items.values() if r['split']==split]
            for g in GROUPS:
                with (output/f'{split}_{g}.jsonl').open('x') as stream:
                    for i,r in enumerate(rows):
                        image=r['review_image'] if g in ('VD','CR') else tools[r['sample_id']]['view_path'] if g=='CT' else r['image']
                        torch.cuda.reset_peak_memory_stats()
                        pred=dict(sample_id=r['sample_id'],group=g,model_input=dict(question=r['question'],observations={}),
                            image_path=image,image_sha256=sha256(image),prompt_sha256=r['prompt_sha256'][g])
                        try:
                            raw=policy.generate([image],prompt(r,g));answer,reason=parse(raw['text'])
                            pred.update(raw=raw,semantic_answer=answer,reason=reason)
                        except Exception as exc:
                            pred.update(raw={},semantic_answer=None,reason=f'inference_failure: {type(exc).__name__}: {exc}')
                        stream.write(json.dumps(pred,ensure_ascii=False,allow_nan=False)+'\n');stream.flush()
                        status=dict(status='inference',split=split,group=g,records=i+1)
                        write_json(output/'status.json',status)
                        if str(pred['reason']).startswith('inference_failure:'):
                            raise RuntimeError(pred['reason'])
                print('COMPLETE',split,g,len(rows),flush=True)
        write_json(output/'status.json',dict(status='complete',tool_records=len(tools),smoke_records=sum(r['split']=='smoke' for r in items.values())*len(GROUPS),dev_records=sum(r['split']=='dev' for r in items.values())*len(GROUPS)))
        write_json(ROOT/'execution.json',dict(path=str(output),status='complete',config_sha256=sha256(output/'config.json')))
    except Exception as exc:
        write_json(output/'status.json',dict(status='failed',error=repr(exc),last_state=status))
        write_json(ROOT/'execution.json',dict(path=str(output),status='failed',error=repr(exc)))
        raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['preflight','prepare','verify','run'])
    parser.add_argument('--model',default='/root/nas/model/Qwen3.5-4B')
    parser.add_argument('--wait-seconds',type=int,default=60)
    args=parser.parse_args()
    if args.action=='preflight':preflight()
    elif args.action=='prepare':prepare(args.model)
    elif args.action=='verify':print(json.dumps(dict(verified=bool(verify()))))
    else:run(args.wait_seconds)
