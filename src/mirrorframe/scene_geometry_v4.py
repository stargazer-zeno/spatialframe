"""S3d camera, relative-depth and object-frame geometry on observed boxes.

Called by scene replay. Each ablation changes one assignment, distance or
orientation assumption. Absolute distances and calibrated poses are unknown.
Inputs are parsed role names, filtered boxes, local depth and measured angles.
"""
import math
import numpy as np

from mirrorframe.entity_binding_v4 import bind, count_angles
from mirrorframe.plane_tools_v4 import lateral_sign

MODES = ('joint','independent','planar','camera','horizontal','reversed')
NEEDS = frozenset(('depth','distance','height','near','facing','side','front','lateral'))


def center(box):
    l,t,r,b = box
    return (l+r)/2, (t+b)/2


def disparity(box, size, field):
    """Take a central 40% by 40% median to reduce border contamination."""
    h,w = field.shape
    l,t,r,b = box
    x,y = center(box)
    dx,dy = (r-l)*.2,(b-t)*.2
    x0,x1 = max(0,math.floor((x-dx)*w/size[0])),min(w,math.ceil((x+dx)*w/size[0]))
    y0,y1 = max(0,math.floor((y-dy)*h/size[1])),min(h,math.ceil((y+dy)*h/size[1]))
    tile = field[y0:y1,x0:x1]
    if not tile.size:
        return None
    v = float(np.median(tile.astype(np.float32)))
    return v if math.isfinite(v) and v >= 0 else None


def unproject(box, size, d, scale, mode):
    """A pinhole approximation with an image-relative inverse-depth offset."""
    w,h = size
    f = max(w,h)
    u,v = center(box)
    x,y = (u-w/2)/f, (h/2-v)/f
    if mode=='planar':
        return np.array([x,y,1+y])
    if d is None or not scale or scale <= 0:
        return None
    z = 1.1*scale/(d+.1*scale)
    return np.array([x*z,y*z,z])


def direction(angles, mode):
    if mode=='camera':
        return np.array([0.,1.])
    if angles is None:
        return None
    v = lateral_sign(*angles)
    if v is None:
        return None
    if mode=='horizontal':
        return np.array([np.sign(v[0]),0.]) if abs(v[0]) > 1e-8 else None
    return np.array(v) * (-1 if mode=='reversed' else 1)


def axis(vector, forward):
    """Signed components towards the reference's right and front, respectively."""
    x,z = forward
    return float(vector @ [z,-x]), float(vector @ forward)


def select(labels, values):
    if not np.isfinite(values).all():
        return None
    order = np.argsort(values)
    j,k = order[-1],order[-2]
    if values[j]-values[k] <= 1e-8:
        return None
    return labels[j]


def decide(q, objs, size, scale, mode):
    task = q.task
    poses = [direction(o.get('angles'), mode) for o in objs[:count_angles(task)]]
    if any(p is None for p in poses):
        return None, 'heading'
    points = []
    if task in NEEDS:
        points = [unproject(o['box'],size,o.get('disparity'),scale,mode) for o in objs]
        if any(p is None for p in points):
            return None,'depth'
    if task in ('height','depth'):
        sign = 1 if q.condition in ('higher','further away from') else -1
        answer = select(q.actors, [sign*p[1 if task=='height' else 2] for p in points])
    elif task=='vertical':
        a,b = [o['box'] for o in objs]
        overlap = max(0,min(a[2],b[2])-max(a[0],b[0]))
        aligned = overlap >= .25*min(a[2]-a[0],b[2]-b[0])
        dy = center(a)[1]-center(b)[1]
        vertical = dy < 0 if q.condition=='above' else dy > 0
        answer = 'yes' if aligned and vertical else 'no'
    elif task=='near':
        sizes = [(o['box'][2]-o['box'][0])*p[2]/max(size) for o,p in zip(objs,points)]
        d = np.linalg.norm((points[0]-points[1])[[0,2]])
        answer = 'next to each other' if d < sum(sizes) else 'far away from each other'
    elif task=='distance':
        answer = select(q.actors[1:], [-np.linalg.norm(p-points[0]) for p in points[1:]])
    elif task in ('similar','parallel'):
        cos = float(poses[0]@poses[1])
        if task=='similar':
            answer = 'same or similar directions' if cos > .5 else 'very different directions'
        else:
            answer = 'parallel' if abs(cos) > math.sqrt(.5) else 'perpendicular'
    elif task in ('view','side','lateral','front','facing'):
        if task=='view':
            # Camera-facing aspect of the crop. No metric point is needed.
            vectors = [np.array([0.,-1.])]
        else:
            vectors = [(p-points[0])[[0,2]] for p in points[1:]]
        if any(np.linalg.norm(v)<1e-8 for v in vectors):
            return None,'coincident'
        coords = [axis(v/np.linalg.norm(v),poses[0]) for v in vectors]
        x,z = coords[0]
        if task=='facing':
            answer = select(q.actors[1:], [c[1] for c in coords])
        elif task=='lateral':
            answer = select(('on the left','on the right'), [-x,x])
        elif task=='front':
            answer = select(('in front of','behind'), [z,-z])
        else:
            answer = select(('front','back','left','right'), [z,-z,-x,x])
    else:
        raise ValueError(task)
    return answer, 'ok' if answer is not None else 'tie'


def replay(q, scene):
    detections = scene['detections']
    answers = {}
    for mode in MODES:
        ids = bind(q.actors,detections,mode!='independent')
        if ids is None:
            reason = 'missing' if any(not detections[n] for n in q.actors) else 'collision'
            answer = None
        else:
            objs = [detections[name][i] for name,i in zip(q.actors,ids)]
            answer,reason = decide(q,objs,scene['size'],scene['scale'],mode)
        answers[mode] = dict(answer=answer, reason=reason, ranks=ids)
    return answers
