"""Build pure-local observations on dev with DINO, RTMW and frozen Qwen3.5-4B.

Usage: paper_p1_local_tools.py RUN. Receives original image and public question.
Target localization and blind quadruped anatomy use separate model requests.
All coordinates are normalized to 0..1000 in VLM responses. Save per-item
inference, status and elapsed time; no external calls or reference answers.
"""
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from PIL import Image, ImageDraw
from mirrorframe.overlay_diagnostic import free_gpus
from mirrorframe.tool_recovery_v5 import CandidateLocator, contact_sheet, JOINTS, selected_tool
from mirrorframe.visual_assistance import render
from native_human_pose_policy import pose_features
from native_joint_evidence import PAWS
from paper_p1_direct import digest,MODELS,save
from paper_p1_evidence import read

BOX = ('Locate the visible subject and the specific body part described by this question. '
       'Only provide boxes, never answer the question. Return JSON {"owner":[x1,y1,x2,y2],'
       '"target":[x1,y1,x2,y2]} using 0..1000 coordinates, or null if ambiguous. ')
PAW = ('Identify this animal’s visible paw centers using its own anatomical left/right. '
       'Return a JSON object with keys left_front,right_front,left_hind,right_hind. '
       'Each visible paw is [x,y] in 0..1000 coordinates. Omit hidden or ambiguous paws.')
SELECT = ('Select the numbered candidate whose yellow rectangle marks the body part described '
          'in the question. Use the original photo and the candidate sheet. Output only the '
          'candidate ID Cnnn, or NONE for ambiguous or invisible. ')
HUMAN = re.compile(r"\b(man|woman|person|boy|girl|child|player|athlete|skater|skier|dancer|rider|runner|surfer|gymnast|swimmer|baby|lady|men|women|people|he|she|his|her)\b", re.I)


def valid(point,n):
    return (isinstance(point,list) and len(point)==n and
            all(type(x) in (float,int) and math.isfinite(x) and 0<=x<=1000 for x in point)
            and (n!=4 or (point[0]<point[2] and point[1]<point[3])))


def packet(text):
    try: return json.loads(re.sub(r'^\s*```(?:json)?\s*|\s*```\s*$','',text.strip()))
    except ValueError: return None


def padded(owner,target,w,h):
    x1,y1=min(owner[0],target[0]),min(owner[1],target[1])
    x2,y2=max(owner[2],target[2]),max(owner[3],target[3])
    dx,dy=.15*(x2-x1),.15*(y2-y1)
    return [max(0,math.floor(x1-dx)),max(0,math.floor(y1-dy)),min(w,math.ceil(x2+dx)),min(h,math.ceil(y2+dy))]


def collect(run):
    idle,_=free_gpus()
    busy=set(subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid','--format=csv,noheader'],text=True).splitlines())
    gpu=next((g for _,g in idle if g not in busy),None)
    if not gpu: raise RuntimeError('No idle GPU')
    os.environ.update(CUDA_VISIBLE_DEVICES=gpu,HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    import torch
    from transformers import AutoProcessor,AutoModelForImageTextToText
    p=MODELS/'Qwen3.5-4B'
    model=AutoModelForImageTextToText.from_pretrained(p,local_files_only=True,dtype=torch.bfloat16,device_map={'':0},attn_implementation='sdpa').eval()
    proc=AutoProcessor.from_pretrained(p,local_files_only=True)
    proc.image_processor.max_pixels=262144
    proc.image_processor.size['longest_edge']=262144
    locator=CandidateLocator(str(MODELS/'grounding-dino-tiny-a2bb814d'),read(MODELS/'rtmw_pose_manifest.json')['path'],device='cuda:0')
    folder=run/'pure_local'
    inputs=read(run/'dev.json')
    routes=set()
    for seed in (20261125,20261126,20261127):
        path=run/'ablation_inputs'/str(seed)/'dev.json'
        assert digest(path)==read(run/'ablation_inputs/seal.json')[str(path.relative_to(run))]
        routes.update(x['id'] for x in read(path) if x['route'])
    identity=dict(worker=digest(Path(__file__)),model=digest(p/'.spatialframe-download.json'),inputs=digest(run/'dev.json'),route_union=sorted(routes))
    lock=folder/'protocol.json'
    if lock.exists(): assert read(lock)==identity
    else: save(lock,identity)
    def generate(images,text,receipts):
        msg=[dict(role='user',content=[*[dict(type='image',image=i) for i in images],dict(type='text',text=text)])]
        data=proc.apply_chat_template(msg,add_generation_prompt=True,enable_thinking=False,tokenize=True,return_dict=True,return_tensors='pt').to(model.device)
        with torch.inference_mode(): pred=model.generate(**data,do_sample=False,max_new_tokens=180)
        suffix=pred[:,data['input_ids'].shape[1]:]
        text=proc.batch_decode(suffix,skip_special_tokens=True)[0].strip()
        receipts.append(dict(output=text,prompt_tokens=data['input_ids'].shape[1],output_tokens=suffix.shape[1]))
        return text
    for i,row in enumerate(inputs):
        key=row['id'];q=row['question'];out=folder/'records'/(key+'.json')
        if out.exists(): continue
        start=time.perf_counter()
        d=dict(id=key,asked=key in routes,available=False,calls=[],side=None,match=None,api_calls=0)
        if d['asked']:
            assert digest(Path(row['image']))==row['image_sha256']
            with Image.open(row['image']) as src: im=src.convert('RGB')
            part=re.search(r'\b(hand|foot|arm|leg|knee|wrist|shoulder|elbow|ankle)\b',q,re.I)
            marked=folder/'images'/(key+'.png');marked.parent.mkdir(parents=True,exist_ok=True)
            w,h=im.size
            if HUMAN.search(q) and part:
                kind=part[1].lower()
                rec=locator.candidates(im,kind,'hip' if kind in ('leg','knee','foot','ankle') else 'shoulder')
                if any(c['status']=='error' for c in rec['calls']): raise RuntimeError('Detector/pose backend failure '+key)
                save(folder/'candidates'/(key+'.json'),rec)
                if rec['candidates']:
                    sheet=folder/'sheets'/(key+'.jpg');contact_sheet(im,rec,sheet)
                    with Image.open(sheet) as s: chosen=generate([im,s.convert('RGB')],SELECT+q,d['calls'])
                    tool=selected_tool(rec,chosen,im.size)
                    if tool['status']=='ok':
                        ob=tool['observations'];d['crop']=padded(ob['subject_box'],ob['target_box'],w,h)
                        render(im,tool,'V3',marked);d['available']=True
                        c=tool['selected_candidate']
                        if c['origin']=='rtmw_joint_envelope':
                            joints=set(c['joints']);hits=[i for i,v in enumerate(JOINTS[kind]) if joints and joints.issubset(v)]
                            if len(hits)==1: d['side']=['left','right'][hits[0]]
                        elif c['origin']=='dino_part':
                            margin=pose_features(tool,kind)[0]
                            d['side']='left' if margin>0 else 'right' if margin<0 else None
            else:
                geo=packet(generate([im],BOX+q,d['calls']))
                if isinstance(geo,dict) and all(valid(geo.get(k),4) for k in ('owner','target')):
                    boxes=[[v*(w if j%2==0 else h)/1000 for j,v in enumerate(geo[k])] for k in ('owner','target')]
                    overlay=im.copy();draw=ImageDraw.Draw(overlay)
                    for b,c in zip(boxes,['#2780e3','#ffab00']):draw.rectangle(b,outline=c,width=3)
                    overlay.save(marked);d['crop']=padded(*boxes,w,h);d['available']=True
                    if len(row['options'])==4:
                        points=packet(generate([im],PAW,d['calls']));box=geo['target']
                        if isinstance(points,dict) and set(points)<=PAWS:
                            hits=[k for k,v in points.items() if valid(v,2) and box[0]<=v[0]<=box[2] and box[1]<=v[1]<=box[3]]
                            if len(hits)==1:d['match']=hits[0]
            if d['available']: d.update(image=str(marked),sha256=digest(marked))
        d['seconds']=time.perf_counter()-start
        save(out,d)
        if (i+1)%50==0:print(i+1,flush=True)
    save(folder/'seal.json',{p.name:digest(p) for p in sorted((folder/'records').glob('*.json'))})


if __name__=='__main__': collect(Path(sys.argv[1]))
