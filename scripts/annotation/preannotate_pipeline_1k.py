"""Run real proposals for pipeline_1k_v1 using existing mapped NAS resources.

Usage: conda run -n spatialframe python scripts/annotation/preannotate_pipeline_1k.py
  --packet data/annotations/pipeline_1k_v1/blind_packet.jsonl --out NEW_RUN.
Consumes original pixels and a neutral limb category from the current question;
records all candidates and real pose predictions, never legacy answers. Uses one
free GPU for DINO and CPU RTMW. No resume or human-confirmation fabrication.
"""
import argparse
import json
import math
import os
import re
from pathlib import Path
import socket
import subprocess
import time

from mirrorframe.assisted import read_blind
from mirrorframe.io import safe_image, sha256, write_json
from mirrorframe.fixed_tools import AutomaticLocator, valid_box
from mirrorframe.fixed_tool_diagnostic import GROUNDING, POSE_MANIFEST, versions
from mirrorframe.expansion import IMAGES
from mirrorframe.geometry import iou
from mirrorframe.overlay_diagnostic import free_gpus

JOINTS=['left_shoulder','right_shoulder','left_elbow','right_elbow','left_wrist','right_wrist',
        'left_hip','right_hip','left_knee','right_knee','left_ankle','right_ankle']


def category(question):
    match=re.search(r'\b(wrists?|knees?|hands?|arms?|foot|feet|shoes?|boots?|skates?|legs?)\b',question.lower())
    if not match:raise ValueError('unsupported limb category')
    word=match.group(1)
    if word in ('foot','feet') or word.startswith(('shoe','boot','skate')):return 'foot'
    return word.rstrip('s')



def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--packet',required=True);parser.add_argument('--out',required=True);parser.add_argument('--limit',type=int);args=parser.parse_args()
    rows=read_blind(args.packet)
    if args.limit:rows=rows[:args.limit]
    out=Path(args.out);out.mkdir(parents=True,exist_ok=False)
    started=time.monotonic();gpu=None
    while time.monotonic()-started<60:
        candidates,raw=free_gpus()
        if candidates:gpu,uuid=candidates[0];break
        time.sleep(min(5,max(0,60-(time.monotonic()-started))))
    if gpu is None:
        write_json(out/'status.json',dict(status='blocked_no_free_gpu',records=0));raise RuntimeError('no free GPU within60 seconds')
    os.environ['CUDA_VISIBLE_DEVICES']=uuid
    import torch
    import numpy as np
    from PIL import Image
    mapping=json.loads(Path('artifacts/visual_assistance_prep_v1/resource_map.json').read_text())
    grounding=Path(mapping['grounding']);pose=mapping['pose']
    if sha256(pose['path'])!=pose['sha256']:raise ValueError('pose weights changed')
    if not grounding.is_dir():raise FileNotFoundError(grounding)
    reference={'grounding_manifest':str(grounding)}
    metadata=dict(host=socket.gethostname(),pid=os.getpid(),created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
        source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        script_sha256=sha256(__file__),packet=args.packet,packet_sha256=sha256(args.packet),rows=len(rows),
        gpu=dict(index=gpu,uuid=uuid,before_load=raw),packages=versions(),grounding_manifest=reference['grounding_manifest'],pose_manifest=pose,
        rules=dict(detector_threshold=.25,text_threshold=.25,person_nms=.7,max_pose_people=8,joint_threshold=.5),
        scope='Machine proposals only; no source answers/options/paired labels; assistant inspection and user review still required',evidence_verified=False)
    (out/'source.py').write_text(Path(__file__).read_text());write_json(out/'run.json',metadata)
    locator=AutomaticLocator(grounding,pose['path']);locator.detector.to('cuda');torch.manual_seed(20261005)
    try:
        with (out/'predictions.jsonl').open('x') as stream:
            for index,r in enumerate(rows,1):
                tick=time.monotonic();record=dict(sample_id=r['sample_id'],is_gold=False)
                path=safe_image(IMAGES,r['image'])
                try:
                    with Image.open(path) as image:im=image.convert('RGB')
                    w,h=im.size;kind=category(r['question']);prompt=f'person. {kind}.'
                    inputs=locator.processor(images=im,text=prompt,return_tensors='pt').to('cuda')
                    t=time.monotonic()
                    with torch.inference_mode():output=locator.detector(**inputs)
                    torch.cuda.synchronize()
                    result=locator.processor.post_process_grounded_object_detection(output,inputs.input_ids,threshold=.25,text_threshold=.25,target_sizes=[(h,w)])[0]
                    boxes=[[max(0,min(float(v),w if k%2==0 else h)) for k,v in enumerate(b)] for b in result['boxes'].tolist()]
                    candidates=[dict(index=j,box=b,score=float(s),label=str(label)) for j,(b,s,label) in enumerate(zip(boxes,result['scores'].tolist(),result['text_labels'])) if valid_box(b,w,h)]
                    record.update(prompt=prompt,candidates=candidates,detector_seconds=time.monotonic()-t)
                    persons=[]
                    for c in sorted((x for x in candidates if x['label']=='person'),key=lambda x:-x['score']):
                        if all(iou(c['box'],p['box'])<.7 for p in persons):persons.append(c)
                    record['person_candidates_before_limit']=len(persons);persons=persons[:8]
                    poses=[];t=time.monotonic()
                    if persons:
                        points,scores=locator.pose(np.array(im)[:,:,::-1].copy(),bboxes=[p['box'] for p in persons])
                        for j,p in enumerate(persons):
                            joints={}
                            for k,name in enumerate(JOINTS,5):
                                x,y=map(float,points[j,k]);confidence=float(scores[j,k]);valid=all(math.isfinite(v) for v in [x,y,confidence]) and confidence>=.5 and 0<=x<=w and 0<=y<=h
                                joints[name]=dict(position=[x,y] if valid else None,score=confidence if math.isfinite(confidence) else None)
                            poses.append(dict(person_candidate=p['index'],box=p['box'],keypoints=joints))
                    record.update(status='ok',poses=poses,pose_seconds=time.monotonic()-t)
                except (ValueError,IndexError) as exc:
                    record.update(status='unavailable',error=repr(exc))
                record.update(image_sha256=sha256(path),seconds=time.monotonic()-tick)
                stream.write(json.dumps(record,ensure_ascii=False,allow_nan=False)+'\n');stream.flush()
                write_json(out/'status.json',dict(status='running',records=index,total=len(rows)))
                print(index,len(rows),record['status'],flush=True)
        write_json(out/'status.json',dict(status='complete',records=len(rows),predictions_sha256=sha256(out/'predictions.jsonl')))
    except Exception as exc:
        write_json(out/'status.json',dict(status='failed',error=repr(exc)));raise


if __name__=='__main__':main()
