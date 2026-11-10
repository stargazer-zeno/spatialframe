"""Candidate-grounded recovery: actual DINO/RTMW geometry, API referent selection.

Called by recover_pipeline_tools.py. Public pixels/question only; no gold or
paired answers. API selects opaque candidate IDs and audits final rendering.
Pose-derived boxes enclose measured joints, never substitute reviewed geometry.
"""
import math
import re
import time
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from .tool_recovery_v4 import RecoveryLocator, api_json, audit
from .vlm_review_api import messages
from .fixed_tools import RULES, valid_box
from .geometry import iou
from .visual_assistance import EDGES

SELECT_PROMPT='''Select the exact visual referent of the current question, NOT its answer.
Image 1 is the original. Image 2 is a contact sheet of automatic candidates.
Each card shows a blue person box, an orange target box, and an opaque candidate ID.
Use only visible pixels and the question to select the specified person's specified
body part. Respect clothes, actions, objects, raised/planted/front/rear relations,
and negation. Ignore the final anatomical/screen left-versus-right answer request.
Do not infer an answer, invent coordinates, or assume any ID encodes anatomical side.
Choose the tightest correct candidate enclosing the requested part, not an entire
person. A wrist/knee/shoulder may be a small joint-centered region. If none is
correct or visibility/identity is ambiguous, return null. Output JSON exactly:
{"candidate_id":"C001 or null", "reason":"at most 45 English words"}.
Use JSON null, not the string null. No other fields.'''

KINDS={'手腕':'wrist','脚踝':'ankle','膝盖':'knee','肩膀':'shoulder','手肘':'elbow',
       '胳膊':'arm','手臂':'arm','小腿':'leg','大腿':'leg','拳头':'hand','手套':'hand',
       '鞋子':'foot','冰鞋':'foot','靴子':'foot','脚':'foot','手':'hand','腿':'leg',
       '臂':'arm','肘':'elbow','鞋':'foot','膝':'knee'}
QUERIES={'hand':'hand. glove.', 'foot':'foot. shoe. skate.', 'arm':'arm.', 'leg':'leg.',
         'wrist':'wrist.', 'ankle':'ankle.', 'knee':'knee.', 'elbow':'elbow.', 'shoulder':'shoulder.'}
JOINTS={'hand':(list(range(91,112)),list(range(112,133))), 'foot':([15,17,18,19],[16,20,21,22]),
        'arm':([5,7,9],[6,8,10]),'leg':([11,13,15],[12,14,16]),'wrist':([9],[10]),
        'ankle':([15],[16]),'knee':([13],[14]),'elbow':([7],[8]),'shoulder':([5],[6])}


def parse_kind(question):
    stem=re.split('属于|中心位于',question)[0]
    terms=re.findall('|'.join(sorted(KINDS,key=len,reverse=True)),stem)
    if not terms:raise ValueError('unsupported target category')
    kind=KINDS[terms[-1]]
    return kind,'hip' if kind in ('foot','leg','ankle','knee') else 'shoulder'


def nms(candidates,w,h,limit=6):
    kept=[]
    for c in sorted(candidates,key=lambda x:-x['score']):
        if not valid_box(c['box'],w,h) or c['score']<RULES['detection_threshold']:continue
        if all(iou(c['box'],x['box'])<.7 for x in kept):kept.append(c)
        if len(kept)==limit:break
    return kept


def joint_valid(points,scores,j,w,h):
    return j<len(points) and all(math.isfinite(float(v)) for v in list(points[j])+[scores[j]]) and scores[j]>=RULES['joint_threshold'] and 0<=points[j][0]<=w and 0<=points[j][1]<=h


def pose_boxes(points,scores,kind,owner,w,h):
    out=[];height=owner[3]-owner[1]
    for indices in JOINTS[kind]:
        valid=[j for j in indices if joint_valid(points,scores,j,w,h)]
        minimum=5 if kind=='hand' else len(indices)
        if len(valid)<minimum:continue
        xs=[float(points[j][0]) for j in valid];ys=[float(points[j][1]) for j in valid]
        pad=max(3.,height*(.02 if len(indices)==1 else .012))
        box=[max(0,min(xs)-pad),max(0,min(ys)-pad),min(w,max(xs)+pad),min(h,max(ys)+pad)]
        if valid_box(box,w,h):out.append(dict(box=box,score=min(float(scores[j]) for j in valid),origin='rtmw_joint_envelope',joints=valid))
    return out


class CandidateLocator(RecoveryLocator):
    def candidates(self,image,kind,family):
        import numpy as np
        started=time.monotonic();w,h=image.size;calls=[];owners=[];candidates=[]
        def call(name,fn,**meta):
            t=time.monotonic();entry=dict(tool=name,**meta);calls.append(entry)
            try:
                value=fn();entry['status']='ok';return value
            except Exception as exc:entry.update(status='error',error=repr(exc));return None
            finally:entry['seconds']=time.monotonic()-t
        detected=call('detect_people',lambda:self.detect(image,'person.'),query='person.') or []
        calls[-1]['detections']=detected
        for owner in nms(detected,w,h):
            box=owner['box'];x1,y1,x2,y2=box;dx=(x2-x1)*.1;dy=(y2-y1)*.1
            crop=[max(0,math.floor(x1-dx)),max(0,math.floor(y1-dy)),min(w,math.ceil(x2+dx)),min(h,math.ceil(y2+dy))]
            raw=None;anchors=(11,12) if family=='hip' else (5,6)
            for pb in (box,crop):
                result=call('pose',lambda:self.pose(np.array(image)[:,:,::-1].copy(),bboxes=[pb]),box=pb)
                if result is None:continue
                pts,sc=result;points=pts[0].tolist();scores=sc[0].tolist()
                raw=dict(points=points,scores=scores,box=pb)
                if all(joint_valid(points,scores,j,w,h) for j in anchors):break
            owners.append(dict(**owner,raw_pose=raw,anchor_family=family))
            owner_index=len(owners)-1
            targets=call('detect_parts',lambda:self.detect(image.crop(crop),QUERIES[kind]),query=QUERIES[kind],crop=crop) or []
            calls[-1]['detections']=targets
            local=[]
            for t in nms(targets,crop[2]-crop[0],crop[3]-crop[1],limit=6):
                b=t['box'];b=[b[0]+crop[0],b[1]+crop[1],b[2]+crop[0],b[3]+crop[1]]
                # A part cannot occupy most of its owner. This is geometry, not a label-based filter.
                ratio=(b[2]-b[0])*(b[3]-b[1])/max(1,(x2-x1)*(y2-y1))
                if ratio>(.7 if kind in ('arm','leg') else .3):continue
                local.append(dict(box=b,score=t['score'],origin='dino_part',label=t['label']))
            if raw:local+=pose_boxes(raw['points'],raw['scores'],kind,box,w,h)
            # Retain both detectors' alternatives; API chooses among actual candidates.
            for t in local[:8]:candidates.append(dict(**t,owner_index=owner_index))
        # IDs carry no anatomical information; assign by visual position, then geometry.
        candidates.sort(key=lambda c:(sum(c['box'][::2]),sum(c['box'][1::2]),c['origin']))
        for i,c in enumerate(candidates):c['id']='C%03d'%(i+1)
        return dict(kind=kind,family=family,owners=owners,candidates=candidates,calls=calls,seconds=time.monotonic()-started,actual_tool=True,is_gold=False)


def contact_sheet(image,record,path):
    cs=record['candidates'];cols=4;tile=280;rows=max(1,math.ceil(len(cs)/cols))
    sheet=Image.new('RGB',(cols*tile,rows*(tile+26)),'white');font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',20)
    for i,c in enumerate(cs):
        im=image.copy();draw=ImageDraw.Draw(im);box=record['owners'][c['owner_index']]['box']
        draw.rectangle(box,outline='#2780e3',width=3);draw.rectangle(c['box'],outline='#ffab00',width=4)
        # Keep person context while magnifying its target, without drawing side labels.
        w,h=im.size;pad=.18*max(box[2]-box[0],box[3]-box[1]);crop=[max(0,int(box[0]-pad)),max(0,int(box[1]-pad)),min(w,math.ceil(box[2]+pad)),min(h,math.ceil(box[3]+pad))]
        im=im.crop(crop);im.thumbnail((tile,tile));x=(i%cols)*tile;y=(i//cols)*(tile+26)
        sheet.paste(im,(x,y+26));ImageDraw.Draw(sheet).text((x+6,y+2),c['id'],fill='black',font=font)
    Path(path).parent.mkdir(parents=True,exist_ok=True);sheet.save(path)


def select(config,image,question,sheet,ids):
    payload=messages(image,question);payload[0]['content']=SELECT_PROMPT
    payload[1]['content'].append(messages(sheet,question)[1]['content'][1])
    r=api_json(config,payload,max_tokens=1800)
    if r['status']=='ok':
        v=r['value']
        if not isinstance(v,dict) or set(v)!={'candidate_id','reason'} or not isinstance(v.get('reason'),str) or (v.get('candidate_id') is not None and v['candidate_id'] not in ids):r.update(status='error',error='invalid selection schema or invented candidate ID')
    return r


def selected_tool(record,selected,image_size):
    w,h=image_size;tool=dict(status='unavailable',version='visual_assistance_v1',recovery_version='tool_recovery_v5',is_gold=False,evidence_verified=False,observations={},dense_points=[],edges=[],failure_kind='no_selected_candidate')
    matches=[c for c in record['candidates'] if c['id']==selected]
    if len(matches)!=1:return tool
    c=matches[0];owner=record['owners'][c['owner_index']];raw=owner['raw_pose']
    tool.update(selected_candidate=c,selected_owner=owner,raw_pose=raw)
    if not raw:tool['failure_kind']='pose_missing';return tool
    points=raw['points'];scores=raw['scores'];indices=(11,12) if record['family']=='hip' else (5,6)
    if not all(joint_valid(points,scores,j,w,h) for j in indices):tool['failure_kind']='pose_missing';return tool
    for j in range(5,17):
        ok=joint_valid(points,scores,j,w,h);tool['dense_points'].append(dict(index=j,position=points[j] if ok else None,score=scores[j] if math.isfinite(scores[j]) else None,available=ok))
    present={p['index'] for p in tool['dense_points'] if p['available']};tool['edges']=[list(e) for e in EDGES if set(e)<=present]
    tool.update(status='ok',failure_kind=None,observations=dict(subject_box=owner['box'],target_box=c['box'],anonymous_anchors=sorted([points[j] for j in indices])))
    return tool
