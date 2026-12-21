"""Marked-car pilot inference used by v4_av2_dev. Inputs are RGB and one question.

Find three rings from RGB, assign detections, and answer via horizontal offsets
or approximate 3D. This parser covers the pilot templates only.
"""
from dataclasses import dataclass
import math
import re

import cv2
import numpy as np


@dataclass(frozen=True)
class CarQuery:
    viewer: str
    target: str
    body: bool


def parse(question):
    text=question.casefold()
    names=re.findall(r'\b(red|green|blue)\b',text)
    body='windshield' in text or 'facing the front' in text
    screen='in the image' in text or 'picture plane' in text
    if len(names)!=2 or len(set(names))!=2 or screen==body:
        return None
    return CarQuery(names[0],names[1],body)


def rings(rgb):
    if type(rgb) is not np.ndarray or rgb.dtype!=np.uint8 or rgb.ndim!=3 or rgb.shape[-1]!=3:
        raise ValueError('expected RGB bytes')
    found={}
    for i,name in enumerate(('red','green','blue')):
        mask=cv2.inRange(rgb,tuple(255*int(j==i) for j in range(3)),tuple(255*int(j==i) for j in range(3)))
        _,_,stats,centers=cv2.connectedComponentsWithStats(mask)
        ids=[k for k,(_,_,w,h,n) in enumerate(stats) if k and 30<=w<=40 and 30<=h<=40 and n>=300]
        if len(ids)!=1:
            return None
        found[name]=centers[ids[0]].tolist()
    return found


def assign(point,detections):
    x,y=point
    choices=[]
    for i,d in enumerate(detections):
        a,b,c,e=d['box']
        if a<=x<=c and b<=y<=e and min(c-a,e-b)>15:
            distance=math.hypot((x-(a+c)/2)/(c-a),(y-(b+e)/2)/(e-b))
            choices.append((distance-.15*d['score'],i))
    return min(choices)[1] if choices else None


def right_score(a,b,yaw):
    dx,dz=b[0]-a[0],b[1]-a[1]
    return -math.cos(yaw)*dx+math.sin(yaw)*dz


def solve(query,obs,options):
    choices=[k.strip().lower() for k in options]
    if sorted(choices)!=['left','right']:
        raise ValueError('bad options')
    if not query or not obs:
        return None
    x=obs['rings'][query.viewer][0]
    y=obs['rings'][query.target][0]
    dx=y-x
    scores={'screen':dx,'heading':dx,'height':dx,'ground':dx,'ray_height':dx}
    mode='screen'
    if query.body:
        a,b=[obs['match'][s] for s in (query.viewer,query.target)]
        theta=obs['yaw']
        if theta is None or a is None:
            mode='no_viewer'
        else:
            sign=-math.cos(theta)*dx
            scores.update(heading=sign,height=sign,ground=sign,ray_height=sign)
            mode='heading_only'
            if b is not None and a!=b:
                mode='both'
                w,h=obs['size']
                f=.85*w
                def lift(index,u,method):
                    box=obs['dets'][index]['box']
                    depth=f/(box[3]-box[1] if method=='height' else max(10.,box[3]-h/2))
                    return ((u-w/2)*depth/f,depth)
                for method in ('height','ground','ray_height'):
                    estimator='ground' if method=='ground' else 'height'
                    yaw=theta+(math.atan2(x-w/2,f) if method=='ray_height' else 0.)
                    scores[method]=right_score(lift(a,x,estimator),lift(b,y,estimator),yaw)
    return dict(pred={k:choices.index('right' if v>0 else 'left') if abs(v)>1e-9 else None
                      for k,v in scores.items()},scores=scores,mode=mode)


def predict(*,pixels,question,options,observe):
    query=parse(question)
    if query is None:
        return None
    return solve(query,observe(pixels,query.viewer),options)
