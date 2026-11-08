"""Generate machine-only semantic proposals for thousand-image visual review.

Usage: PYTHONPATH=src python scripts/annotation/propose_pipeline_1k.py
--preannotation RUN --out NEW_RUN [--limit N]. Uses local base VLM without an
adapter and real detector/pose proposals; never accepts labels or records reviews.
"""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import socket
import time
from mirrorframe.io import read_jsonl,write_json,sha256
from mirrorframe.pipeline_1k import ROOT
from mirrorframe.geometry import iou,box_valid,screen_relation
from mirrorframe.model import HFPolicy,parse_json_response
from mirrorframe.pipeline_v1 import available_gpu
from mirrorframe.visual_training import claim_gpu

PROMPT='''请仅依据图片和下面的问题，识别问题指向的人物与肢体，为后续审核提供候选，不要猜测遮挡的身体侧别。用中文描述人物和目标动作，不要在描述中写该肢体的身体左或右。人物描述以人物/男子/女子/男孩/女孩/运动员等名词结束；目标描述以手/手臂/脚/腿结束。框为原图坐标归一化到0至1000的[x1,y1,x2,y2]。仅输出JSON：{"status":"ok或unavailable","owner_description":"...","target_description":"...","owner_box":[0,0,1000,1000],"target_box":[0,0,1000,1000],"body_identity":"left或right或unknown","reason":"可见证据或不确定原因"}。body_identity是人物自身的解剖侧别，不是画面左右。若问题不唯一或图像不足以确定，返回unavailable。
严格要求：target_description必须保留原问题指向的具体动作或物体，例如“握着球拍的手”“举起的手臂”，不能只写“手”“脚”“手臂”“腿”。owner_description应保留区分人物所需的服饰/位置，不能在多人图中只写“男子”。不要把身体左右答案写入任一描述。不要改选另一个更容易识别的肢体。
原始问题：'''


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--preannotation',required=True);ap.add_argument('--out',required=True);ap.add_argument('--limit',type=int);a=ap.parse_args()
    pred=Path(a.preannotation);st=json.loads((pred/'status.json').read_text())
    if st['status']!='complete':raise ValueError('complete actual preannotation required')
    rows=read_jsonl(ROOT/'blind_packet.jsonl');poses={r['sample_id']:r for r in read_jsonl(pred/'predictions.jsonl')}
    if a.limit:rows=rows[:a.limit]
    gpu=claim_gpu(available_gpu());out=Path(a.out);out.mkdir(parents=True,exist_ok=False)
    import torch
    torch.set_num_threads(4);torch.manual_seed(20260920)
    mapping=json.loads(Path('artifacts/visual_assistance_prep_v1/resource_map.json').read_text())
    config=dict(host=socket.gethostname(),pid=os.getpid(),gpu=gpu,model=mapping['base_model'],adapter=None,seed=20260920,max_pixels=262144,max_new_tokens=384,prompt=PROMPT,packet_sha256=sha256(ROOT/'blind_packet.jsonl'),preannotation=str(pred),preannotation_sha256=sha256(pred/'predictions.jsonl'),script_sha256=sha256(__file__),accepted=False,evidence_verified=False)
    write_json(out/'config.json',config);(out/'source.py').write_text(Path(__file__).read_text());model=HFPolicy(mapping['base_model'],max_new_tokens=384);counts=Counter();completed=0
    try:
        with (out/'proposals.jsonl').open('x') as stream:
            for r in rows:
                path=Path('data/mirrorqa_dedup_v1/images')/r['image'];pr=poses[r['sample_id']]
                raw=model.generate([str(path)],PROMPT+r['question']);record=dict(sample_id=r['sample_id'],image_sha256=sha256(path),raw=raw,accepted=False,human_review=None,assistant_review=None,evidence_verified=False)
                try:
                    d=parse_json_response(raw['text']);record['model_proposal']=d
                    if d.get('status')!='ok' or d.get('body_identity') not in ('left','right'):raise ValueError('model_unavailable')
                    w,h=r['image_width'],r['image_height']
                    boxes={k:[float(v)*(w if j%2==0 else h)/1000 for j,v in enumerate(d[k])] for k in ['owner_box','target_box']}
                    if not all(box_valid(b,w,h) for b in boxes.values()):raise ValueError('invalid_box')
                    if not pr.get('poses'):raise ValueError('no_real_pose')
                    pose=max(pr['poses'],key=lambda x:iou(x['box'],boxes['owner_box']))
                    overlap=iou(pose['box'],boxes['owner_box'])
                    if overlap<.3:raise ValueError('uncertain_pose_association')
                    points={k:v['position'] for k,v in pose['keypoints'].items()};family='shoulder' if 'upper' in r['image'] else 'hip';anchors=[points.get(s+'_'+family) for s in ('left','right')]
                    if any(x is None for x in anchors):raise ValueError('missing_anchors')
                    anchor=[sum(p[k] for p in anchors)/2 for k in (0,1)];screen=screen_relation(boxes['target_box'],anchor,max(2,.02*(boxes['owner_box'][2]-boxes['owner_box'][0])))
                    if screen not in ('left','right'):raise ValueError('ambiguous_screen')
                    owner=d['owner_description'].strip();target=d['target_description'].strip()
                    if not owner or not target:raise ValueError('missing_description')
                    if target in ('手','手臂','脚','腿','左手','右手','左脚','右脚'):raise ValueError('nonidentifying_target_description')
                    import re
                    if re.search(r'左手|右手|左脚|右脚|左臂|右臂|左腿|右腿|身体左|身体右|自身左|自身右',target):raise ValueError('answer_in_target_description')
                    stem=owner+'的'+target
                    record.update(status='pending_visual_review',owner_box=boxes['owner_box'],target_box=boxes['target_box'],body_identity=d['body_identity'],screen_answer=screen,keypoints=points,pose_candidate=pose['person_candidate'],pose_iou=overlap,pair_questions={'body':stem+'属于其自身的左侧还是右侧？','screen':stem+'中心位于该人物'+('双肩' if family=='shoulder' else '双髋')+'中点的画面左侧还是画面右侧？'},label_origin='base_vlm_and_actual_pose_proposal')
                except (ValueError,KeyError,TypeError,IndexError) as exc:record.update(status='unresolved',failure=str(exc))
                stream.write(json.dumps(record,ensure_ascii=False,allow_nan=False)+'\n');stream.flush();completed+=1;counts[record['status']]+=1
                write_json(out/'status.json',dict(status='running',completed=completed,total=len(rows),counts=dict(counts),accepted=0));print(completed,len(rows),record['status'],flush=True)
        write_json(out/'status.json',dict(status='complete_proposals_only',completed=completed,total=len(rows),counts=dict(counts),accepted=0,raw_sha256=sha256(out/'proposals.jsonl'),evidence_verified=False))
    except BaseException as exc:
        write_json(out/'status.json',dict(status='failed',completed=completed,error=repr(exc),accepted=0));raise

if __name__=='__main__':main()
