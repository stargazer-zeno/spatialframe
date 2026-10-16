"""Practical question-only query adapter and opt-in fixed locator v3.

Call adapt(question) for CPU translation or AutomaticLocatorV3(image, question)
for real localization. Inputs exclude IDs, paths, labels and reviewed geometry.
Ordinary untranslated modifiers are warnings; negation and missing structure fail.
The legacy locator, weights, thresholds and candidate rules remain frozen.
"""
import re
import math
import time

from .fixed_tools import AutomaticLocator, RULES, choose, queries as legacy_queries

VERSION = 'query_repair_v3'
ROLES = {
    '长曲棍球运动员': 'lacrosse player', '网球运动员': 'tennis player',
    '足球运动员': 'soccer player', '速滑运动员': 'speed skater',
    '花滑运动员': 'figure skater', '投掷运动员': 'throwing athlete',
    '击球手': 'batter', '击球者': 'batter', '投球者': 'pitcher',
    '接飞盘者': 'frisbee player', '攀岩者': 'climber', '滑冰者': 'skater',
    '运动员': 'athlete', '球员': 'player', '女子': 'woman', '女孩': 'girl',
    '男子': 'man', '男孩': 'boy', '婴儿': 'baby', '孩子': 'child',
    '长者': 'elderly person', '人物': 'person', '人': 'person',
}
OBJECTS = {
    '乒乓球拍': 'table tennis paddle', '羽毛球拍': 'badminton racket',
    '网球拍': 'tennis racket', '球拍': 'racket', '遥控器': 'remote control',
    '吹风机': 'hair dryer', '麦克风': 'microphone', '甜甜圈': 'donut',
    '酒杯': 'wine glass', '球棒': 'baseball bat', '剪刀': 'scissors',
    '飞盘': 'frisbee', '雨伞柄': 'umbrella handle', '伞柄': 'umbrella handle',
    '勺子': 'spoon', '餐叉': 'fork', '长柄铲': 'long handled shovel',
    '椅子': 'chair', '篮球': 'basketball', '足球': 'soccer ball', '球': 'ball',
    '刀': 'knife',
}
PARTS = {'手臂':'arm', '手':'hand', '腿':'leg', '脚':'foot', '鞋':'foot', '靴子':'foot', '靴':'foot'}
COLORS = {'深蓝':'dark blue','浅蓝':'light blue','深色':'dark','浅色':'light colored',
          '白':'white','黑':'black','红':'red','蓝':'blue','灰':'gray','粉':'pink',
          '橙':'orange','黄':'yellow','绿':'green'}
CLOTHES = {'短袖':'shirt','衬衫':'shirt','上衣':'shirt','球衣':'jersey','比赛服':'uniform',
           '运动服':'sportswear','外套':'jacket','西装':'suit','训练背心':'training vest',
           '背心':'tank top','短裤':'shorts','裤':'pants','裙子':'dress','裙':'dress',
           '衣':'shirt','衫':'shirt','帽':'hat'}
OWNER_MODIFIERS = {'前景':'in the foreground','后景':'in the background','后方':'in the background',
                   '最左侧':'on the left','最右侧':'on the right','左侧':'on the left','右侧':'on the right',
                   '最左':'on the left','最右':'on the right','戴眼镜':'wearing glasses',
                   '戴墨镜':'wearing sunglasses','戴头盔':'wearing a helmet',
                   '坐着':'sitting','站着':'standing','跃起':'jumping','赤膊':'shirtless'}


def alternatives(mapping):
    return '|'.join(re.escape(k) for k in sorted(mapping, key=len, reverse=True))


def residue(text):
    return re.sub(r'[的着了、，\s]', '', text)


def adapt(question):
    """Return status/reasons, legacy conversion, warnings and a non-executable draft on failure."""
    if not isinstance(question, str):
        raise TypeError('only the current question string is accepted')
    try:
        old = legacy_queries(question)
    except ValueError as exc:
        old = {'error': str(exc)}
    result = dict(version=VERSION, status='unavailable', reasons=[], warnings=[], original=old,
                  queries=None, draft=None)
    stem = re.split('属于|中心位于', question)[0]
    if re.search(r'没有|尚未|未|不|没|非', stem):
        result['reasons'].append('unsupported_negation')
    match = re.fullmatch(r'(.*(?:'+alternatives(ROLES)+r'))的(.+)', stem)
    if not match:
        result['reasons'].append('unsupported_owner_target_structure')
        return result
    owner, target = match.groups()
    part = re.search(r'('+alternatives(PARTS)+r')$', target)
    if not part:
        result['reasons'].append('unsupported_target_category')
        return result
    category = PARTS[part.group()]
    desc = target[:part.start()]
    role = re.search(r'('+alternatives(ROLES)+r')$', owner)
    owner_rest = owner[:role.start()]
    owner_terms = [ROLES[role.group()]]
    if re.search(r'\d+号', owner_rest):
        result['reasons'].append('unsupported_jersey_identity')
    color_pattern = r'('+alternatives(COLORS)+r')(?:色)?('+alternatives(CLOTHES)+r')'
    def color(m):
        owner_terms.append('wearing '+COLORS[m[1]]+' '+CLOTHES[m[2]])
        return ''
    owner_rest = re.sub(color_pattern, color, owner_rest)
    direction = None
    for term in sorted(OWNER_MODIFIERS, key=len, reverse=True):
        if term in owner_rest:
            phrase = OWNER_MODIFIERS[term]
            owner_terms.append(phrase)
            if phrase in ('on the left','on the right'):
                direction = phrase.rsplit(' ',1)[-1]
            owner_rest = owner_rest.replace(term, '')
    owner_rest = re.sub('穿着|穿', '', owner_rest)
    if residue(owner_rest):
        result['reasons'].append('unsupported_owner_modifier:'+residue(owner_rest))
    target_terms = []
    # Relations cannot be inferred from a generic category or a positive holding query.
    if re.search('身前|身后|身体前|身体后|靠近|板头|板后|嘴边|裤袋|支撑|行进|接触|拉链|向后', desc):
        result['reasons'].append('unsupported_target_relation')
    object_match = re.search(alternatives(OBJECTS), desc)
    if object_match:
        word = object_match.group()
        action = re.search(r'伸向|拿着|握着|持着|抓着|提着|拿|握|持|抓|提', desc)
        if not action:
            result['reasons'].append('unsupported_object_action')
        else:
            target_terms.append(('reaching toward ' if action.group()=='伸向' else 'holding ')+OBJECTS[word])
            desc = desc[:action.start()]+desc[action.end():]
        desc = desc.replace(word, '', 1)
    for term, english in [('高举','raised'),('举起','raised'),('抬起','raised'),
                          ('向前迈出','stepping forward'),('悬空下垂','hanging down'),('弯曲','bent'),('伸直','extended'),('踢出','kicking'),('伸出','extended')]:
        if term in desc:
            target_terms.append(english);desc=desc.replace(term,'')
    desc = desc.replace('并','')
    if residue(desc):
        result['reasons'].append('unsupported_target_modifier:'+residue(desc))
    q = dict(owner_text=owner,target_text=target,owner_query=' '.join(owner_terms)+'.',
             target_query=' '.join([category]+target_terms)+'.',direction=direction,
             anchor_family='shoulder' if category in ('hand','arm') else 'hip')
    result['draft'] = q
    fatal = {'unsupported_negation', 'unsupported_owner_target_structure', 'unsupported_target_category'}
    result['warnings'] = [r for r in result['reasons'] if r not in fatal]
    result['reasons'] = [r for r in result['reasons'] if r in fatal]
    if len({p for p in owner_terms if p in ('on the left', 'on the right')}) > 1:
        result['reasons'].append('conflicting_owner_direction')
    if not result['reasons']:
        result.update(status='ok',queries=q)
    return result


class AutomaticLocatorV3(AutomaticLocator):
    """Opt-in entry; inherits original model loading/detection and exact selection rules."""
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
            trace=adapt(question);record['query_trace']=trace
            if trace['status'] != 'ok':
                raise ValueError('; '.join(trace['reasons']))
            q=trace['queries'];record['queries']=q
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


def main():
    """CPU query trace by default; explicit local image/weights opt into localization."""
    import argparse
    import json
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--question',required=True)
    parser.add_argument('--image')
    parser.add_argument('--grounding')
    parser.add_argument('--pose')
    args=parser.parse_args()
    if args.image:
        if not args.grounding or not args.pose:
            parser.error('--image requires existing --grounding and --pose paths')
        from PIL import Image
        with Image.open(args.image) as im:
            result=AutomaticLocatorV3(args.grounding,args.pose)(im.convert('RGB'),args.question)
    else:
        result=adapt(args.question)
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
