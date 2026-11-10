"""API question translation and real detector/pose recovery for failed V3 tools.

Called by run_tool_recovery_v4.py with public pixels/question only. API plans
contain no geometry or answer. Frozen detector thresholds and V3 rendering are
retained; DINO may run on an explicitly assigned GPU, RTMW remains on CPU.
"""
import json
import math
import re
import time
import urllib.request

from .fixed_tools import AutomaticLocator, RULES, choose
from .visual_assistance import EDGES
from .vlm_review_api import messages

PLAN_PROMPT = '''Translate the current Chinese visual question into precise English
object-detection queries. Do NOT answer the question or infer anatomical left/right.
No images, annotations or answers are available. Identify the specified person and
the requested hand/wrist/arm/elbow/glove/foot/shoe/skate/leg/knee, retaining clothes,
actions, object associations and screen positions explicitly stated in the stem.
Ignore the final left-or-right answer alternatives, never put them in a query.
Return only JSON with these exact fields:
{"supported":true,"owner_queries":["person description."],
"target_queries":["target body part with its defining relation."],
"anchor_family":"shoulder|hip","direction":null,"warnings":[]}.
Provide at most TWO semantically equivalent concise phrasings in each query list.
Do not weaken identifying constraints merely to obtain a detection. direction is
left/right only for an explicit screen-leftmost/rightmost OWNER, otherwise null.
Use shoulder for upper limbs and hip for lower limbs. Negation determining the
target, unresolved contradictory identity, or unsupported target: supported=false,
empty query lists, warning explaining why. Never convert negative to positive.
Queries must be English. Do not return coordinates, body_identity, or answers.
'''

AUDIT_PROMPT = '''You are an offline visual tool reviewer, NOT an answer labeler.
You see the original image and a tool-rendered version, plus the current question.
The blue box should identify its specified person, the orange box its exact target
body part/object, green dots are automatic joints. Judge only localization and
visible geometry; do NOT answer anatomical or screen left/right questions.
Return only JSON: {"verdict":"pass|reject|uncertain", "owner_ok":true,
"target_ok":true,"anchors_ok":true,"reason":"at most 50 English words"}.
Use null for uncertain booleans. Pass only if person, target and relevant visible
shoulder/hip reference anchors are correct. A plausible box on the wrong limb or
on a held object when a hand is asked is reject. Occluded/unclear is uncertain.
These are machine proposals, not verified annotations. Do not invent coordinates.
'''


def api_json(config, payload, max_tokens=1800):
    """Persist raw provider response/errors; never expose keys in returned records."""
    start=time.monotonic(); result={}
    body=dict(model=config['VLM_MODEL'],messages=payload,temperature=0,max_tokens=max_tokens)
    req=urllib.request.Request(config['VLM_BASE_URL'].rstrip('/')+'/chat/completions',
        data=json.dumps(body).encode(),headers={'Authorization':'Bearer '+config['VLM_API_KEY'],'Content-Type':'application/json'})
    try:
        with urllib.request.urlopen(req,timeout=float(config.get('VLM_TIMEOUT_SECONDS',60))) as response:
            result.update(http_status=response.status,raw=json.load(response))
        choice=result['raw']['choices'][0]
        if choice.get('finish_reason')=='length':raise ValueError('truncated response')
        text=choice['message']['content'].strip()
        if text.startswith('```'):text=text.split('\n',1)[1].rsplit('```',1)[0]
        result.update(value=json.loads(text),status='ok')
    except Exception as exc:
        result.update(status='error',error=type(exc).__name__+': '+str(exc))
    result['seconds']=time.monotonic()-start
    return json.loads(json.dumps(result).replace(config['VLM_API_KEY'],'[REDACTED]'))


def validate_plan(value, question):
    keys={'supported','owner_queries','target_queries','anchor_family','direction','warnings'}
    if not isinstance(value,dict) or set(value)!=keys:raise ValueError('invalid plan fields')
    if type(value['supported']) is not bool:raise ValueError('invalid support flag')
    if value['anchor_family'] not in ('shoulder','hip'):raise ValueError('invalid anchors')
    if value['direction'] not in (None,'left','right'):raise ValueError('invalid direction')
    if not isinstance(value['warnings'],list) or not all(isinstance(s,str) for s in value['warnings']):raise ValueError('invalid warnings')
    stem=re.split('属于|中心位于',question)[0]
    if value['supported'] and re.search('没有|尚未|未|不|没|非',stem):raise ValueError('critical negation unsupported')
    for key in ('owner_queries','target_queries'):
        qs=value[key]
        if not isinstance(qs,list) or len(qs)>2 or (value['supported'] and not qs):raise ValueError('invalid query list')
        for q in qs:
            if not isinstance(q,str) or not 1<=len(q)<=220 or not q.isascii():raise ValueError('invalid English query')
            if re.search(r'anatomical|body_identity|semantic_answer|\bleft or right\b',q,re.I):raise ValueError('answer contamination')
    if value['direction'] and not re.search('最左|最右|画面左侧|画面右侧|左侧|右侧',stem):raise ValueError('invented owner direction')
    return value


def plan(config,question):
    if not isinstance(question,str):raise TypeError('public question string required')
    rec=api_json(config,[{'role':'system','content':PLAN_PROMPT},{'role':'user','content':question}])
    if rec['status']=='ok':
        try:validate_plan(rec['value'],question)
        except ValueError as exc:rec.update(status='error',error=str(exc))
    return rec


def audit(config,image,view,question):
    payload=messages(image,question)
    payload[0]['content']=AUDIT_PROMPT
    payload[1]['content'].append(messages(view,question)[1]['content'][1])
    rec=api_json(config,payload)
    if rec['status']=='ok':
        value=rec['value']
        if (not isinstance(value,dict) or value.get('verdict') not in ('pass','reject','uncertain') or
            any(value.get(k) is not None and type(value[k]) is not bool for k in ('owner_ok','target_ok','anchors_ok')) or
            not isinstance(value.get('reason'),str) or
            (value.get('verdict')=='pass' and any(value.get(k) is not True for k in ('owner_ok','target_ok','anchors_ok')))):
            rec.update(status='error',error='invalid audit schema')
    rec.update(provenance='api_model_review',human_review=None,evidence_verified=False)
    return rec


class RecoveryLocator(AutomaticLocator):
    """Actual DINO/RTMW, no API-provided boxes and no gold-dependent selection."""
    def __init__(self,grounding,pose,device='cpu'):
        super().__init__(grounding,pose)
        self.device=device
        self.detector.to(device)

    def detect(self,image,text):
        inputs=self.processor(images=image,text=text,return_tensors='pt').to(self.device)
        with self.torch.inference_mode():output=self.detector(**inputs)
        result=self.processor.post_process_grounded_object_detection(output,inputs.input_ids,
            threshold=RULES['detection_threshold'],text_threshold=RULES['text_threshold'],target_sizes=[image.size[::-1]])[0]
        w,h=image.size
        return [dict(box=[max(0.,min(float(v),float(w if j%2==0 else h))) for j,v in enumerate(b)],score=float(s),label=str(l))
            for b,s,l in zip(result['boxes'].tolist(),result['scores'].tolist(),result['text_labels'])]

    def __call__(self,image,question,query_plan):
        import numpy as np
        start=time.monotonic();w,h=image.size
        rec=dict(status='unavailable',observations={},calls=[],is_gold=False,
            version='visual_assistance_v1',recovery_version='tool_recovery_v4',dense_points=[],edges=[],
            evidence_verified=False,backend='API question-only plan + Grounding DINO '+self.device+' + RTMW CPU')
        phase='query_unavailable'
        def call(name,fn,**metadata):
            item=dict(tool=name,**metadata);rec['calls'].append(item);tick=time.monotonic()
            try:
                result=fn();item['status']='ok';return result,item
            except Exception as exc:item.update(status='error',error=str(exc));raise
            finally:item['seconds']=time.monotonic()-tick
        def detection(im,queries,name,direction=None):
            last=None
            for text in queries:
                candidates,item=call(name,lambda:self.detect(im,text),query=text)
                item['candidates']=candidates
                try:return choose(candidates,*im.size,direction)
                except ValueError as exc:
                    item['selection_error']=str(exc);last=exc
                    if 'ambiguous' in str(exc):raise
            raise last or ValueError('no query')
        def crop_box(box,padding):
            x1,y1,x2,y2=box;dx=(x2-x1)*padding;dy=(y2-y1)*padding
            return [max(0,math.floor(x1-dx)),max(0,math.floor(y1-dy)),min(w,math.ceil(x2+dx)),min(h,math.ceil(y2+dy))]
        try:
            q=validate_plan(query_plan,question);rec['queries']=q
            if not q['supported']:raise ValueError('unsupported query')
            phase='owner_detection_failed';owner=detection(image,q['owner_queries'],'locate_owner',q['direction']);rec['selected_owner']=owner
            crop=crop_box(owner['box'],RULES['crop_padding']);rec['target_crop']=crop
            phase='target_detection_failed';target=detection(image.crop(crop),q['target_queries'],'locate_target');b=target['box']
            target=dict(target,box=[b[0]+crop[0],b[1]+crop[1],b[2]+crop[0],b[3]+crop[1]]);rec['selected_target']=target
            phase='pose_missing';indices=(5,6) if q['anchor_family']=='shoulder' else (11,12)
            points=scores=None
            for box in (owner['box'],crop_box(owner['box'],.2)):
                (points,scores),item=call('pose_anchors',lambda:self.pose(np.array(image)[:,:,::-1].copy(),bboxes=[box]),box=box,family=q['anchor_family'])
                valid=lambda j: all(math.isfinite(float(v)) for v in list(points[0,j])+[scores[0,j]]) and float(scores[0,j])>=RULES['joint_threshold'] and 0<=float(points[0,j,0])<=w and 0<=float(points[0,j,1])<=h
                item['anchors']=[dict(position=points[0,j].tolist(),score=float(scores[0,j])) for j in indices]
                item['anchors_valid']=all(valid(j) for j in indices)
                if item['anchors_valid']:break
            if not item['anchors_valid']:raise ValueError('missing/low-confidence anchors after bounded retry')
            rec['raw_pose']=dict(points=points.tolist(),scores=scores.tolist())
            for j in range(5,17):
                rec['dense_points'].append(dict(index=j,position=points[0,j].tolist() if valid(j) else None,score=float(scores[0,j]) if math.isfinite(float(scores[0,j])) else None,available=valid(j)))
            present={p['index'] for p in rec['dense_points'] if p['available']};rec['edges']=[list(e) for e in EDGES if set(e)<=present]
            rec.update(status='ok',observations=dict(target_box=target['box'],subject_box=owner['box'],anonymous_anchors=sorted([points[0,j].tolist() for j in indices])),failure_kind=None)
        except Exception as exc:rec.update(error=type(exc).__name__+': '+str(exc),failure_kind=phase)
        rec.update(elapsed_seconds=time.monotonic()-start,tool_calls=len(rec['calls']))
        return rec
