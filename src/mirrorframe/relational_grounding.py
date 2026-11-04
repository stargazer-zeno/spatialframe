"""Question-only relational grounding and deterministic visual observations.

Called by relational_tool_probe and later online tool callers with only image
pixels/path and the current question. A frozen base VLM predicts normalized
person/target boxes; strict parsing never repairs invalid output. Rendering
returns automatic boxes, a padded subject crop, and an unmarked control.
No gold geometry, anatomical side identities, or answer predictions are inputs.
"""
import json
import math
import re
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

from .io import sha256

VERSION = 'relational_grounding_v1'
CANVAS = 512
PADDING = .15
GROUND_PROMPT = (
    '请只定位图像中的人物和所描述的肢体，不回答该肢体的左右侧。'
    '完整保留人物身份、衣着、位置和动作关系，先找到人物，再找到该人物的指定部位。'
    '输出唯一JSON对象，且只能有subject_box和target_box两个字段。'
    '每个框为[x_min,y_min,x_max,y_max]，横纵坐标都按原图尺寸归一到0至1000。'
    'subject_box框住该人物全身可见范围，target_box紧贴所指部位。'
    '无法确定人物或目标时两个字段都为null。不要输出解释、侧别、置信度或其他字段。\n'
    '定位描述：'
)


def referent(question):
    """Remove only the answer-query suffix; preserve Chinese relational text."""
    if not isinstance(question, str):
        raise TypeError('current question must be text')
    match = re.fullmatch(r'(.+?)(?:属于.+|中心位于.+)', question)
    if not match:
        raise ValueError('unsupported question suffix')
    return match[1]


def grounding_history(image, question):
    return [dict(role='user', content=[dict(type='image', image=str(image)),
        dict(type='text', text=GROUND_PROMPT + referent(question))])]


def _unique(pairs):
    if len(pairs) != len(dict(pairs)):
        raise ValueError('duplicate JSON key')
    return dict(pairs)


def parse_boxes(text):
    """Accept only finite normalized geometry; failure remains unavailable."""
    result = dict(status='unavailable', boxes=None, reason=None, is_gold=False)
    try:
        obj = json.loads(text, object_pairs_hook=_unique)
        if not isinstance(obj, dict) or set(obj) != {'subject_box', 'target_box'}:
            raise ValueError('unexpected schema')
        if obj['subject_box'] is None and obj['target_box'] is None:
            result['reason'] = 'model_abstained'
            return result
        for box in obj.values():
            if (not isinstance(box, list) or len(box) != 4 or
                any(type(x) not in (int, float) or not math.isfinite(x) for x in box) or
                not 0 <= box[0] < box[2] <= 1000 or
                not 0 <= box[1] < box[3] <= 1000):
                raise ValueError('invalid normalized box')
        subject, target = obj['subject_box'], obj['target_box']
        cx, cy = (target[0]+target[2])/2, (target[1]+target[3])/2
        dx, dy = (subject[2]-subject[0])*.1, (subject[3]-subject[1])*.1
        if not (subject[0]-dx <= cx <= subject[2]+dx and
                subject[1]-dy <= cy <= subject[3]+dy):
            raise ValueError('target center outside predicted person')
        result.update(status='ok', boxes=obj)
    except (ValueError, TypeError) as exc:
        result['reason'] = str(exc)
    return result


def canvas(image):
    """Aspect-preserving RGB letterbox shared by every additional image."""
    return ImageOps.pad(image.convert('RGB'), (CANVAS, CANVAS),
                        method=Image.Resampling.LANCZOS, color=(32, 32, 32))


def render(image, observation, output):
    """Render only accepted automatic geometry; never create a fallback view."""
    if observation.get('is_gold') is not False:
        raise ValueError('automatic provenance required')
    if observation['status'] != 'ok':
        return dict(status='unavailable', views={}, reason=observation['reason'])
    parsed = parse_boxes(json.dumps(observation['boxes']))
    if parsed['status'] != 'ok':
        raise ValueError('changed/invalid geometry')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    w, h = image.size
    boxes = {name: [v*(w if i % 2 == 0 else h)/1000 for i, v in enumerate(box)]
             for name, box in parsed['boxes'].items()}
    marked = image.convert('RGB').copy()
    draw = ImageDraw.Draw(marked)
    draw.rectangle(boxes['subject_box'], outline='#2780e3', width=2)
    draw.rectangle(boxes['target_box'], outline='#ffab00', width=3)
    x1, y1, x2, y2 = boxes['subject_box']
    dx, dy = (x2-x1)*PADDING, (y2-y1)*PADDING
    crop = [max(0, math.floor(x1-dx)), max(0, math.floor(y1-dy)),
            min(w, math.ceil(x2+dx)), min(h, math.ceil(y2+dy))]
    views = {}
    # The crop contains untouched pixels, no arrows, labels, or side identities.
    for name, source in [('BOX', marked), ('CROP', image.crop(crop)), ('O', image)]:
        path = output/(name+'.png')
        canvas(source).save(path)
        views[name] = dict(path=str(path.resolve()), sha256=sha256(path), size=[CANVAS, CANVAS])
    return dict(status='ok', views=views, pixel_boxes=boxes, crop_box=crop,
                canvas=CANVAS, padding=PADDING, is_gold=False, evidence_verified=False)
