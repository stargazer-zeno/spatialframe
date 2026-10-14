"""Frozen prompt/view candidates for assisted-input calibration and tool transfer.

Called by input_search: pixels plus current question and declared observations
produce model requests. Reviewed anatomical identities/answers are never inputs.
Rendering is deterministic; crops retain the whole owner and target with context.
"""
import json
import math
from pathlib import Path
from PIL import Image

from .assisted_sft import AUX_INSTRUCTION
from .expansion_diagnostic import prompt as baseline_prompt
from .overlay_diagnostic import render
from .paired_diagnostic import parse as direct_parse

GROUPS=('C0','F0','CR','FR','NR','ZR','HR','SR','CT','FT','NT','ZT','HT','ST')
REVIEWED=('CR','FR','NR','ZR','HR','SR')
AUTOMATIC=('C0','F0','CT','FT','NT','ZT','HT','ST')


def frame_of(question):
    if '画面左侧还是画面右侧' in question:return 'screen'
    if '属于其自身的左侧还是右侧' in question:return 'body'
    raise ValueError('unrecognized current-question reference frame')


def observations(row):
    question=row['question'];target=question.split('属于')[0].rsplit('的',1)[-1]
    if '双肩' in question or any(s in target for s in ('手','臂','肘','肩','胳膊')):joint='shoulder'
    elif '双髋' in question or any(s in target for s in ('脚','腿','膝','鞋','靴','髋')):joint='hip'
    else:raise ValueError('unrecognized anchor family in current question')
    points=[row['keypoints'][side+'_'+joint] for side in ('left','right')]
    if any(p is None or len(p)!=2 for p in points):raise ValueError('missing reviewed anchors')
    return dict(target_box=row['target_box'],subject_box=row['owner_box'],anonymous_anchors=sorted(points))


def render_views(original,obs,overlay,crop):
    render(original,obs,overlay)
    with Image.open(overlay) as im:
        width,height=im.size;boxes=[obs['target_box'],obs['subject_box']]
        x1=min(b[0] for b in boxes);y1=min(b[1] for b in boxes)
        x2=max(b[2] for b in boxes);y2=max(b[3] for b in boxes)
        dx=(x2-x1)*.15;dy=(y2-y1)*.15
        bounds=[max(0,math.floor(x1-dx)),max(0,math.floor(y1-dy)),min(width,math.ceil(x2+dx)),min(height,math.ceil(y2+dy))]
        im.crop(bounds).save(crop,format='PNG')
    return dict(crop_box_original=bounds,coordinate_space='crop pixels; original-image numeric fields not supplied to crop variant')


def frame_prompt(question):
    frame=frame_of(question)
    if frame=='body':
        instruction=('本题只判断目标肢体属于人物自身的左侧还是右侧。先辨认人物的朝向、躯干及目标肢体与身体的连接；'
                     '正面、背面、侧身或扭转时都不能把画面左右直接当成人物左右。不要默认某一侧。')
    else:
        instruction=('本题只判断画面左右。比较目标框中心的横坐标与题目指定双肩或双髋中点的横坐标：'
                     '前者较小答left，较大答right；不要用人物自身的身体左右代替画面关系。')
    return (instruction+' 若有叠加标记，红框表示目标，蓝框表示所属人物，两个黄点是无左右身份标签的肩点或髋点。'
            '只返回JSON对象，且仅含semantic_answer，值为left、right或unknown。不要解释，不要代码围栏。\n当前问题：'+question)


def request(item,group,tool=None):
    if group not in GROUPS:raise ValueError('unknown input variant')
    method=group[0];kind=group[1];obs={};image=item['image'];crop_metadata=None
    if kind=='R':
        obs=item['review_observations'];overlay=item['review_image'];crop=item['review_crop'];crop_metadata=item['review_crop_metadata']
    elif kind=='T':
        if tool is None:raise ValueError('real tool record required')
        if tool['status']=='ok':obs=tool['observations'];overlay=tool['view_path'];crop=tool['crop_path'];crop_metadata=tool['crop_metadata']
    if obs and method in ('C','F','H','S'):image=overlay
    if obs and method=='Z':image=crop
    if method=='C':text=baseline_prompt(dict(question=item['question']),'C0')
    elif method=='S':text=AUX_INSTRUCTION+item['question']
    else:
        text=frame_prompt(item['question'])
        if method in ('N','H'):
            text+='\n观察坐标使用原图像素，框为[xmin,ymin,xmax,ymax]，点无身体左右身份标签。\n观察：'+json.dumps(obs,ensure_ascii=False,allow_nan=False)
        if method=='Z' and obs:text+='\n当前图像为包含完整所属人物和目标的上下文裁剪，没有水平翻转；画面左右方向保持。'
    return dict(image=image,prompt=text,has_observations=bool(obs),crop_metadata=crop_metadata if method=='Z' and obs else None)


def parse(text,group):
    if not group.startswith('S'):return direct_parse(text)
    try:
        def unique(pairs):
            obj={}
            for k,v in pairs:
                if k in obj:raise ValueError('duplicate key')
                obj[k]=v
            return obj
        value=json.loads(text,object_pairs_hook=unique)
        if not isinstance(value,dict) or set(value)!={'state','semantic_answer'}:raise ValueError('expected state and semantic_answer')
        if value['semantic_answer'] not in ('left','right','unknown'):raise ValueError('invalid answer')
        state=value['state']
        if not isinstance(state,dict) or set(state)!={'frame','target_box','owner_box','body_identity'}:raise ValueError('state schema mismatch')
        if state['frame'] not in ('body','screen','unknown') or state['body_identity'] not in ('left','right','unknown'):raise ValueError('state category invalid')
        for key in ('target_box','owner_box'):
            box=state[key]
            if box is not None and (not isinstance(box,list) or len(box)!=4 or not all(isinstance(x,(int,float)) and math.isfinite(x) for x in box)):
                raise ValueError('state box malformed')
        return value['semantic_answer'],None
    except (ValueError,TypeError,KeyError) as exc:return None,'invalid_response: '+str(exc)
