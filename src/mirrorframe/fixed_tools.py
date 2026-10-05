"""Question-only automatic localization for the fixed-tool development contrast.

Called by fixed_tool_diagnostic with a PIL image and the current Chinese question.
Runs Grounding DINO on CPU for owner/target and RTMW on its predicted owner box.
Returns actual proposals, scores, timing and anonymous shoulder/hip observations;
never receives accepted boxes, gold, paired questions or reviewed descriptions.
"""
import math
import re
import time
from pathlib import Path

from .geometry import iou

RULES = dict(detection_threshold=.25, text_threshold=.25, nms_iou=.7,
             score_margin=.02, joint_threshold=.5, crop_padding=.1,
             failure_policy='Any missing/ambiguous component: no overlay, original image with identical C prompt',
             owner_selection='Grounding score after NMS; explicit screen-left/right owner uses extreme box center',
             pose='RTMW on predicted DINO owner, no reviewed matching; only two anonymous anchors exposed')


def queries(question):
    """A fixed lexicon, not per-sample translations or image/answer lookup."""
    stem = re.split('属于|中心位于', question)[0]
    match = re.search(r'运动员|球员|击球者|滑冰者|接飞盘者|女子|男子|女孩|男孩|婴儿', stem)
    if match:
        owner, target = stem[:match.end()], stem[match.end():].lstrip('的')
    elif '的' in stem:
        owner, target = stem.split('的', 1)
    else:
        raise ValueError('unrecognized question structure')
    category = 'arm' if '手臂' in target else 'hand' if '手' in target else 'leg' if '腿' in target else 'foot' if any(w in target for w in ('鞋','脚','靴')) else None
    if not category:
        raise ValueError('unrecognized target category')
    noun = 'baby' if '婴儿' in owner else 'woman' if any(w in owner for w in ('女子','女孩')) else 'boy' if '男孩' in owner else 'man' if '男子' in owner else 'person'
    colors = {'白':'white','黑':'black','红':'red','蓝':'blue','灰':'gray','粉':'pink','橙':'orange','黄':'yellow','深色':'dark'}
    clothes = [('衣','shirt'),('衫','shirt'),('外套','jacket'),('背心','tank top'),('裙','dress'),('裤','pants'),('帽','hat')]
    for color, english in colors.items():
        for clothing, translated in clothes:
            if color+clothing in owner:
                noun += f' wearing {english} {translated}'
    if '戴眼镜' in owner or '戴墨镜' in owner:
        noun += ' wearing glasses'
    direction = 'left' if '最左' in owner or '左侧' in owner else 'right' if '最右' in owner or '右侧' in owner else None
    if direction:
        noun += ' on the '+direction
    if '前景' in owner:
        noun += ' in the foreground'
    target_query = category
    objects = {'网球拍':'tennis racket','遥控器':'remote control','吹风机':'hair dryer','麦克风':'microphone',
               '甜甜圈':'donut','酒杯':'wine glass','球棒':'baseball bat','剪刀':'scissors','飞盘':'frisbee',
               '伞柄':'umbrella','勺子':'spoon','刀':'knife','球':'ball'}
    for word, english in objects.items():
        if word in target:
            action = 'reaching toward' if '伸向' in target else 'holding'
            target_query += f' {action} a {english}'
            break
    if category in ('foot','leg'):
        if '抬起' in target or '高举' in target:
            target_query = 'raised '+category
        elif '向前' in target:
            target_query = category+' stepping forward'
    return dict(owner_text=owner, target_text=target, owner_query=noun+'.',
                target_query=target_query+'.', direction=direction,
                anchor_family='shoulder' if category in ('arm','hand') else 'hip')


def valid_box(box, width, height):
    return len(box)==4 and all(math.isfinite(float(x)) for x in box) and 0<=box[0]<box[2]<=width and 0<=box[1]<box[3]<=height


def choose(candidates, width, height, direction=None):
    ranked = sorted((c for c in candidates if valid_box(c['box'],width,height)
                     and c['score']>=RULES['detection_threshold']), key=lambda c:-c['score'])
    kept = []
    for candidate in ranked:
        if all(iou(candidate['box'], c['box']) < RULES['nms_iou'] for c in kept):
            kept.append(candidate)
    if not kept:
        raise ValueError('no valid detection')
    if direction:
        return sorted(kept,key=lambda c:(c['box'][0]+c['box'][2])/2,reverse=direction=='right')[0]
    if len(kept)>1 and kept[0]['score']-kept[1]['score']<RULES['score_margin']:
        raise ValueError('ambiguous detections')
    return kept[0]


def coordinate_answer(observation):
    """Screen-only calculator; caller must never apply it to body questions."""
    if observation.get('status') != 'ok':
        return 'unknown'
    x = sum(observation['observations']['target_box'][::2])/2
    midpoint = sum(p[0] for p in observation['observations']['anonymous_anchors'])/2
    return 'left' if x<midpoint else 'right' if x>midpoint else 'unknown'


class AutomaticLocator:
    def __init__(self, grounding_path, pose_path):
        import torch
        import cv2
        import onnxruntime as ort
        from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
        from rtmlib import RTMPose
        torch.set_num_threads(4)
        cv2.setNumThreads(2)
        self.torch = torch
        self.processor = AutoProcessor.from_pretrained(grounding_path,local_files_only=True)
        self.detector = AutoModelForZeroShotObjectDetection.from_pretrained(grounding_path,local_files_only=True).eval()
        original = ort.InferenceSession
        def limited(*args, **kwargs):
            options = kwargs.pop('sess_options',None) or ort.SessionOptions()
            options.intra_op_num_threads=4;options.inter_op_num_threads=1
            return original(*args,sess_options=options,**kwargs)
        ort.InferenceSession = limited
        try:
            if not Path(pose_path).is_file():
                raise FileNotFoundError('local pose weights required')
            self.pose = RTMPose(str(pose_path),model_input_size=(192,256),to_openpose=False,backend='onnxruntime',device='cpu')
        finally:
            ort.InferenceSession = original

    def detect(self, image, text):
        inputs = self.processor(images=image,text=text,return_tensors='pt')
        with self.torch.inference_mode():
            output = self.detector(**inputs)
        result = self.processor.post_process_grounded_object_detection(output,inputs.input_ids,
            threshold=RULES['detection_threshold'],text_threshold=RULES['text_threshold'],target_sizes=[image.size[::-1]])[0]
        w,h=image.size
        return [dict(box=[max(0.,min(float(v),float(w if j%2==0 else h))) for j,v in enumerate(box)],
                     score=float(score),label=str(label))
                for box,score,label in zip(result['boxes'].tolist(),result['scores'].tolist(),result['text_labels'])]

    def __call__(self, image, question):
        import numpy as np
        started=time.perf_counter()
        record=dict(status='unavailable',observations={},calls=[],is_gold=False,
                    backend='Grounding DINO tiny + RTMW; CPU; deterministic fixed flow')
        def call(name, operation, **metadata):
            item=dict(tool=name,status='running',**metadata)
            record['calls'].append(item)
            tick=time.perf_counter()
            try:
                value=operation();item['status']='ok'
                return value,item
            except Exception as exc:
                item.update(status='error',error=f'{type(exc).__name__}: {exc}')
                raise
            finally:
                item['seconds']=time.perf_counter()-tick
        try:
            q=queries(question);record['queries']=q
            w,h=image.size
            owners,item=call('locate_owner',lambda:self.detect(image,q['owner_query']),query=q['owner_query'])
            item['candidates']=owners
            owner=choose(owners,w,h,q['direction']);record['selected_owner']=owner
            x1,y1,x2,y2=owner['box'];dx=(x2-x1)*RULES['crop_padding'];dy=(y2-y1)*RULES['crop_padding']
            crop=[max(0,math.floor(x1-dx)),max(0,math.floor(y1-dy)),min(w,math.ceil(x2+dx)),min(h,math.ceil(y2+dy))]
            targets,item=call('locate_target',lambda:self.detect(image.crop(crop),q['target_query']),query=q['target_query'],crop_box=crop)
            item['candidates']=targets
            target=choose(targets,crop[2]-crop[0],crop[3]-crop[1]);b=target['box']
            target=dict(target,box=[b[0]+crop[0],b[1]+crop[1],b[2]+crop[0],b[3]+crop[1]])
            record['selected_target']=target
            (points,scores),item=call('pose_anchors',lambda:self.pose(np.array(image)[:,:,::-1].copy(),bboxes=[owner['box']]),family=q['anchor_family'])
            indices=(5,6) if q['anchor_family']=='shoulder' else (11,12)
            anchors=[dict(position=[float(v) for v in points[0,j]],score=float(scores[0,j])) for j in indices]
            anchors.sort(key=lambda a:tuple(a['position']))
            item['anchors']=anchors
            if any(a['score']<RULES['joint_threshold'] or not all(math.isfinite(v) for v in a['position'])
                   or not (0<=a['position'][0]<=w and 0<=a['position'][1]<=h) for a in anchors):
                raise ValueError('missing or low-confidence anchor')
            record.update(status='ok',observations=dict(target_box=target['box'],subject_box=owner['box'],
                                                       anonymous_anchors=[a['position'] for a in anchors]))
        except Exception as exc:
            record['error']=f'{type(exc).__name__}: {exc}'
        record['elapsed_seconds']=time.perf_counter()-started
        record['tool_calls']=len(record['calls'])
        return record
