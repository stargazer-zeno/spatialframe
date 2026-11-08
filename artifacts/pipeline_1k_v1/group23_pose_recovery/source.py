"""Actual two-image annotation-only pose recovery; not a V3 tool observation.
Usage: PYTHONPATH=src python source.py. Reads original pixels, existing RTMW and
explicit annotation crops; writes raw machine keypoints, without accepted labels.
"""
from pathlib import Path
import json,math,time,socket,os
import numpy as np
from PIL import Image
import onnxruntime as ort
from rtmlib import RTMPose
from mirrorframe.io import read_jsonl,write_json,write_jsonl,sha256
out=Path(__file__).resolve().parent
mapping=json.loads(Path('artifacts/visual_assistance_prep_v1/resource_map.json').read_text())
original=ort.InferenceSession
def limited(*a,**kw):
 options=kw.pop('sess_options',None) or ort.SessionOptions();options.intra_op_num_threads=2;options.inter_op_num_threads=1
 return original(*a,sess_options=options,**kw)
ort.InferenceSession=limited
try:pose=RTMPose(mapping['pose']['path'],model_input_size=(192,256),to_openpose=False,backend='onnxruntime',device='cpu')
finally:ort.InferenceSession=original
rows=read_jsonl('artifacts/runs/20261108T044844Z_pengxingchen-91_pipeline_1k_semantic_full/proposals.jsonl');items={r['sample_id']:r for r in read_jsonl('data/annotations/pipeline_1k_v1/blind_packet.jsonl')}
JOINTS=['left_shoulder','right_shoulder','left_elbow','right_elbow','left_wrist','right_wrist','left_hip','right_hip','left_knee','right_knee','left_ankle','right_ankle']
records=[]
for n,box,origin in [(447,[114,69,297,333],'assistant original-image annotation crop'),(450,[262.1255187988281,31.4979305267334,428.07513427734375,431.98040771484375],'original DINO person_candidate2; omitted by top8 pose limit')]:
 p=rows[n-1];item=items[p['sample_id']];path=Path('data/mirrorqa_dedup_v1/images')/item['image'];im=Image.open(path).convert('RGB');tick=time.monotonic();points,scores=pose(np.array(im)[:,:,::-1].copy(),bboxes=[box]);joints={}
 for k,name in enumerate(JOINTS,5):
  x,y=map(float,points[0,k]);score=float(scores[0,k]);valid=all(math.isfinite(v) for v in [x,y,score]) and score>=.5 and 0<=x<=im.width and 0<=y<=im.height
  joints[name]=dict(position=[x,y] if valid else None,score=score)
 records.append(dict(sample_id=p['sample_id'],ordinal=n,image_sha256=sha256(path),status='ok',is_gold=False,poses=[dict(person_candidate=0,box=box,keypoints=joints)],crop_origin=origin,seconds=time.monotonic()-tick,evidence_verified=False))
write_jsonl(out/'predictions.jsonl',records)
write_json(out/'run.json',dict(host=socket.gethostname(),pid=os.getpid(),scope='annotation only; assistant crop allowed; not frozen V3',pose=mapping['pose'],source_sha256=sha256(__file__),predictions_sha256=sha256(out/'predictions.jsonl'),status='complete',evidence_verified=False))
print(json.dumps(records,ensure_ascii=False))
