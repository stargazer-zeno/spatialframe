"""Run real CPU RTMW on explicit assistant owner ROIs missed by detection.

Usage: conda run -n spatialframe python scripts/annotation/supplement_expansion_pose.py
  --base-run RUN --out NEW_RUN. Reads blind images and visual owner proposals;
produces a versioned copy of base predictions with additional real poses, raw
scores, inspection sheets and provenance. Never accepts labels or overwrites base.
"""
import argparse
import copy
import json
import math
import os
from pathlib import Path
import socket
import subprocess
import time

from mirrorframe.expansion import IMAGES
from mirrorframe.fixed_tool_diagnostic import POSE_MANIFEST
from mirrorframe.geometry import box_valid
from mirrorframe.io import read_jsonl, write_jsonl, write_json, sha256, safe_image
from supervise_expansion import ROOT, JOINTS


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-run',required=True);parser.add_argument('--out',required=True)
    args=parser.parse_args();out=Path(args.out);out.mkdir(parents=True,exist_ok=False)
    import cv2
    import numpy as np
    import onnxruntime as ort
    from PIL import Image, ImageDraw, ImageFont
    from rtmlib import RTMPose
    cv2.setNumThreads(2)
    original=ort.InferenceSession
    def limited(*a,**kw):
        opts=kw.pop('sess_options',None) or ort.SessionOptions()
        opts.intra_op_num_threads=4;opts.inter_op_num_threads=1
        return original(*a,sess_options=opts,**kw)
    manifest=json.loads(POSE_MANIFEST.read_text())
    ort.InferenceSession=limited
    try:model=RTMPose(manifest['path'],model_input_size=(192,256),to_openpose=False,backend='onnxruntime',device='cpu')
    finally:ort.InferenceSession=original
    rows=read_jsonl(ROOT/'blind_packet.jsonl');decisions=read_jsonl(ROOT/'visual_review.jsonl')
    base=Path(args.base_run)/'predictions.jsonl';pred=copy.deepcopy(read_jsonl(base));byid={r['sample_id']:r for r in pred}
    selected=[d for d in decisions if (d['pose_candidate'] is None and d['owner_box'] is not None) or d['index']==376]
    write_json(out/'run.json',dict(host=socket.gethostname(),pid=os.getpid(),created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
        source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),script_sha256=sha256(__file__),
        base_run=args.base_run,base_predictions_sha256=sha256(base),visual_review_sha256=sha256(ROOT/'visual_review.jsonl'),
        pose_manifest=manifest,backend='RTMW CPU, four threads',evidence_verified=False,indices=[d['index'] for d in selected]))
    (out/'source.py').write_text(Path(__file__).read_text())
    raw=[];views=[]
    for d in selected:
        r=rows[d['index']-1];assert r['sample_id']==d['sample_id']
        w,h=r['image_width'],r['image_height'];box=[v*(w if j%2==0 else h) for j,v in enumerate(d['owner_box'])]
        assert box_valid(box,w,h)
        im=Image.open(safe_image(IMAGES,r['image'])).convert('RGB');tick=time.monotonic()
        pts,scores=model(np.array(im)[:,:,::-1].copy(),bboxes=[box])
        joints={}
        for k,name in enumerate(JOINTS,5):
            x,y=map(float,pts[0,k]);score=float(scores[0,k])
            valid=all(math.isfinite(v) for v in (x,y,score)) and score>=.5 and 0<=x<=w and 0<=y<=h
            joints[name]=dict(position=[x,y] if valid else None,score=score if math.isfinite(score) else None)
        candidate=1000+d['index'];record=dict(index=d['index'],sample_id=r['sample_id'],person_candidate=candidate,box=box,keypoints=joints,
            roi_origin='assistant_visual_owner_proposal',seconds=time.monotonic()-tick,image_sha256=sha256(safe_image(IMAGES,r['image'])))
        raw.append(record);byid[r['sample_id']]['poses'].append(record)
        overlay=im.copy();draw=ImageDraw.Draw(overlay);draw.rectangle(box,outline='blue',width=2)
        for name,joint in joints.items():
            if joint['position']:
                x,y=joint['position'];draw.ellipse((x-3,y-3,x+3,y+3),fill='lime');draw.text((x+3,y),name,fill='yellow',stroke_width=1,stroke_fill='black')
        tile=Image.new('RGB',(1000,600),'white');ImageDraw.Draw(tile).text((5,5),str(d['index'])+' real RTMW on assistant ROI',fill='black')
        for j,pic in enumerate([im,overlay]):pic.thumbnail((490,550));tile.paste(pic,(j*500,40))
        views.append(tile);print(d['index'],flush=True)
    for start in range(0,len(views),3):
        sheet=Image.new('RGB',(1000,600*len(views[start:start+3])),'white')
        for j,tile in enumerate(views[start:start+3]):sheet.paste(tile,(0,j*600))
        sheet.save(out/f'inspection_{start//3+1:02d}.jpg',quality=95)
    write_jsonl(out/'supplement.jsonl',raw);write_jsonl(out/'predictions.jsonl',pred)
    write_json(out/'status.json',dict(status='complete',supplement_records=len(raw),records=len(pred),predictions_sha256=sha256(out/'predictions.jsonl')))


if __name__=='__main__':main()
