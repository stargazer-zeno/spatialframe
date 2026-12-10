"""Construct and score blinded wrong-target dev inputs for the P6b intervention.

Usage: RUN prepare|forward. Keep the original clean crop context around the
original and substitute target via the same 15% owner/target crop rule. Record
which examples admit a distinct observed distractor. No answers are read.
"""
import argparse
import json
import math
from pathlib import Path
from PIL import Image

from mirrorframe.io import sha256
from mirrorframe.pipeline_full import draw_view
from mirrorframe.tool_recovery_v5 import selected_tool
from mirrorframe.visual_assistance import render
from native_answer_rl import forward
from native_semantic_evidence import JOINTS, compatible, pose_features
from native_joint_evidence import anatomical_option
from paper_p1_direct import INPUT
from paper_p4_sft import idle
from paper_p5_sources import load,store
from run_native_joint_evidence import DEV_PUBLIC
from score_native_gain_gate import rotations


def disjoint(a,b):
    return a[2]<=b[0] or b[2]<=a[0] or a[3]<=b[1] or b[3]<=a[1]


def crop(boxes,w,h):
    x,y=min(b[0] for b in boxes),min(b[1] for b in boxes)
    u,v=max(b[2] for b in boxes),max(b[3] for b in boxes)
    dx,dy=(u-x)*.15,(v-y)*.15
    return [max(0,math.floor(x-dx)),max(0,math.floor(y-dy)),min(w,math.ceil(u+dx)),min(h,math.ceil(v+dy))]


def distractor(item, observation, evidence, dest):
    root=Path(item['tool_record']).parent.parent
    key=item['id']
    dest.parent.mkdir(parents=True,exist_ok=True)
    with Image.open(item['image']) as im:
        w,h=im.size
        if item['route']=='limb_v3':
            pack=load(root/'human_candidates'/(key+'.json'))['record']
            old=observation['tool']['selected_candidate']
            for c in sorted(pack['candidates'],key=lambda c:str(c['id'])):
                if not disjoint(old['box'],c['box']):
                    continue
                tool=selected_tool(pack,c['id'],im.size)
                if tool['status']!='ok':
                    continue
                view=render(im.convert('RGB'),tool,'V3',dest)
                if view['fallback']:
                    continue
                side=None
                if compatible(item):
                    if c['origin']=='rtmw_joint_envelope':
                        joints=set(c.get('joints',[]))
                        sides=[s for s,g in enumerate(JOINTS[item['part']]) if joints and joints<=set(g)]
                        if len(sides)==1:side=('left','right')[sides[0]]
                    elif c['origin']=='dino_part':
                        margin=pose_features(tool,item['part'])[0]
                        if margin:side='left' if margin>0 else 'right'
                return dict(kind='distinct_detector_candidate',old_box=old['box'],box=c['box'],units='pixels',
                            crop=crop([tool['selected_owner']['box'],c['box']],w,h),side=side,match=None)
            return None
        geom=load(root/'items'/key/'normalized_geometry.json')['value']
        old=geom['target_box']
        if old is None:return None
        points=(evidence or {}).get('paw_centers') or {}
        alternatives=list(geom['evidence_boxes'])
        for _,(x,y) in sorted(points.items()):
            alternatives.append([max(0,x-20),max(0,y-20),min(1000,x+20),min(1000,y+20)])
        for box in alternatives:
            if not disjoint(box,old):continue
            identities=[s for s,(x,y) in points.items() if box[0]<=x<=box[2] and box[1]<=y<=box[3]]
            opts=[anatomical_option(x) for x in item['options']]
            match=opts.index(identities[0]) if len(identities)==1 and identities[0] in opts else None
            draw_view(item['image'],dict(geom,target_box=box),dest)
            boxes=[geom['owner_box'],box,*geom['evidence_boxes']]
            px=[[v*(h if i%2 else w)/1000 for i,v in enumerate(b)] for b in boxes]
            return dict(kind='distinct_observed_region',old_box=old,box=box,units='normalized_1000',
                        crop=crop(px,w,h),side=None,match=match)
        return None


def prepare(run):
    dev=INPUT/'dev.json'
    assert sha256(dev)==load(run/'protocol.json')['dev']
    path=DEV_PUBLIC/'public_evidence.json'
    assert sha256(path)==load(DEV_PUBLIC/'public_evidence_freeze.json')['evidence_sha256']
    ev={r['id']:r for r in load(path)}
    result=[]
    for it in load(dev):
        key=it['id']
        row=dict(id=key,changed=False,reason='no_clean_observation')
        if it['observation']:
            rec=Path(it['tool_record'])
            assert sha256(rec)==it['tool_record_sha256'] and sha256(it['image'])==it['image_sha256']
            obs=load(rec)['observation']
            dest=run/'intervene/images'/(key+'.png')
            change=distractor(it,obs,ev.get(key),dest)
            if change:
                row.update(change,changed=True,reason='distractor_available',image=str(dest),sha256=sha256(dest))
            else:row['reason']='no_disjoint_observed_distractor'
        result.append(row)
    store(run/'intervene/inputs.json',result)
    store(run/'intervene/input_seal.json',dict(rows=sha256(run/'intervene/inputs.json'),worker=sha256(Path(__file__)),
                                              protocol=sha256(run/'protocol.json')))


def collect(run):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText,AutoProcessor
    inputs=run/'intervene/inputs.json'
    assert sha256(inputs)==load(run/'intervene/input_seal.json')['rows']
    plan=load(run/'protocol.json')
    assets=load(run/'source_freeze.json')['assets']
    items=load(INPUT/'dev.json')
    gpu,_=idle()
    model_dir='/root/nas/model/Qwen3.5-4B'
    proc=AutoProcessor.from_pretrained(model_dir,local_files_only=True)
    proc.image_processor.max_pixels=proc.image_processor.size['longest_edge']=262144
    for seed in plan['seeds']:
        adapter,=[Path(p) for p in assets if p.endswith(f'/{seed}/adapter/adapter_model.safetensors') and 'p4_9b_' not in p]
        assert sha256(adapter)==assets[str(adapter)]
        model=PeftModel.from_pretrained(AutoModelForImageTextToText.from_pretrained(model_dir,dtype=torch.bfloat16,
            attn_implementation='sdpa',device_map={'':0},local_files_only=True),adapter.parent).eval()
        out=run/'intervene'/str(seed)
        out.mkdir()
        with torch.inference_mode(),(out/'scores.jsonl').open('x',buffering=1) as stream:
            for it,row in zip(items,load(inputs),strict=True):
                assert it['id']==row['id']
                values=[]
                if row['changed']:
                    assert sha256(row['image'])==row['sha256']
                    values=[forward(model,proc,dict(image=row['image'],crop=row['crop'],question=it['question'],options=opts)).tolist()
                            for _,_,opts in rotations(it['options'])]
                stream.write(json.dumps(dict(id=it['id'],values=values))+'\n')
        store(out/'seal.json',dict(rows=sha256(out/'scores.jsonl'),gpu=gpu,inputs=sha256(inputs)))
        del model
        torch.cuda.empty_cache()


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('run',type=Path);cli.add_argument('stage',choices=('prepare','forward'))
    args=cli.parse_args()
    (prepare if args.stage=='prepare' else collect)(args.run.resolve())
