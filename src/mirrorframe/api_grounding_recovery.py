"""Actual API localization with CPU RTMW, independent of old annotation geometry.

Used by recover_pipeline_tools_api.py. A fresh public-image/question request
produces model-predicted boxes, not review labels or verified coordinates. Actual
pose inference supplies joints; a separate API rendering check gates acceptance.
"""
import math
from .tool_recovery_v4 import api_json
from .vlm_review_api import messages
from .fixed_tools import valid_box
from .tool_recovery_v5 import selected_tool as candidate_tool

GROUND_PROMPT='''You are an actual visual grounding TOOL, not an answer labeler.
Given the original image and current question, locate the specified person and the
exact requested body part. Respect clothes, actions, object associations, positions
and negation. Ignore the final question asking anatomical/screen left or right:
DO NOT answer it or output body_identity. No other answers or annotation boxes
are provided. Return your own predicted axis-aligned bounding boxes, normalized
0..1000 over the ORIGINAL image, [xmin,ymin,xmax,ymax]. The person box encloses the
specified visible person; target box tightly encloses the exact requested hand,
foot/shoe, wrist, arm, leg, knee or shoulder, not the held object or entire person.
For a joint use a small visible joint region. If identity/target is ambiguous or
not visible enough to localize, supported=false and both boxes=null. Output only
JSON with these fields: {"supported":true,"owner_box":[0,0,1000,1000],
"target_box":[0,0,100,100],"reason":"at most 40 English words describing the referent"}.
These are machine predictions, not verified evidence. Do not invent keypoints.'''


def ground(config,image,question):
    payload=messages(image,question);payload[0]['content']=GROUND_PROMPT
    r=api_json(config,payload,max_tokens=1800)
    if r['status']=='ok':
        try:validate(r['value'])
        except (ValueError,TypeError) as exc:r.update(status='error',error=str(exc))
    return r


def validate(v):
    if not isinstance(v,dict) or set(v)!={'supported','owner_box','target_box','reason'} or type(v['supported']) is not bool or not isinstance(v['reason'],str):raise ValueError('invalid grounding schema')
    for name in ('owner_box','target_box'):
        b=v[name]
        if not v['supported']:
            if b is not None:raise ValueError('unsupported must have null boxes')
        elif not isinstance(b,list) or len(b)!=4 or any(type(x) not in (int,float) or not math.isfinite(x) for x in b) or not valid_box(b,1000,1000):raise ValueError('invalid predicted box')
    return v


def selected_tool(record,selected,image_size):
    t=candidate_tool(record,selected,image_size)
    t.update(recovery_version='tool_recovery_v6_api',backend='fresh API predicted boxes + real RTMW CPU; separate API check required')
    return t
