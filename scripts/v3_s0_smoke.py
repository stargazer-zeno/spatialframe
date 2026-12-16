"""Run one local RGB test with frozen DINO/RTMW observations and new metric depth and orientation models.

Usage: python scripts/v3_s0_smoke.py OUTPUT [--device cpu|cuda]. Writes a signed-input smoke receipt.
"""
import argparse
import hashlib
import json
import os
import socket
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from mirrorframe.depth_3d_local import Depth3DEstimator
from mirrorframe.orient_3d_local import Orient3DEstimator, fuse_pose_orientation

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    parser.add_argument('--protocol',type=Path,default=ROOT/'reports/v2_r0_readiness/protocol.json')
    args = parser.parse_args()
    torch.set_num_threads(4)
    protocol = args.protocol.read_bytes()
    if hashlib.sha256(protocol).hexdigest()!='23aaf3d1870761755b425bc9e63303c035702e1525ebba2718328d4491698259':
        raise ValueError('R0 protocol digest changed')
    cfg = json.loads(protocol)
    rows = json.loads((Path(cfg['official'])/'train.json').read_bytes())
    row = next(r for r in rows if r['id']=='1d74e5de5ac5bb042e9e')
    for path,sha in [('image','image_sha256'),('tool_record','tool_record_sha256')]:
        if hashlib.sha256(Path(row[path]).read_bytes()).hexdigest()!=row[sha]:
            raise ValueError(path)
    obs = json.loads(Path(row['tool_record']).read_bytes())['observation']['tool']
    im = Image.open(row['image']).convert('RGB')
    box = obs['observations']['subject_box']
    depth = Depth3DEstimator(device=args.device)(im,[box])
    oa = Orient3DEstimator(device=args.device)(im.crop(box))
    joints = {}
    for name,idx in [('left_shoulder',5),('right_shoulder',6),('left_hip',11),('right_hip',12)]:
        point = next((p for p in obs['dense_points'] if p['index']==idx and p['available']),None)
        if point:
            x,y = np.rint(point['position']).astype(int)
            if 0 <= x < im.width and 0 <= y < im.height:
                z = depth['depth'][y,x].item()
                joints[name] = dict(x=(x-(im.width-1)/2)*z/depth['f_px'],z=z,score=point['score'])
    prob = np.asarray(oa['p_oa'])
    out = dict(id=row['id'],image_sha256=row['image_sha256'],tool_record_sha256=row['tool_record_sha256'],
               box=box,f_px=depth['f_px'],objects=depth['objects'],oa=oa,keypoints=joints,
               entropy_nats=float(-np.dot(prob[prob>0],np.log(prob[prob>0]))),
               fusion=fuse_pose_orientation(oa,joints,'human',depth['objects'][0]['sigma_p'][2]),size=im.size,device=args.device,
               host=socket.gethostname(),utc=datetime.now(timezone.utc).isoformat(),
               run_id=os.environ.get('GPUQ_JOB_ID') or datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ-')+socket.gethostname(),
               evidence_verified=False)
    args.output.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
