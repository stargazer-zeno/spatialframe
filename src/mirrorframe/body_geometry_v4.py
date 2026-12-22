"""Body-frame geometry for S3d MirrorQA, called by pose, patch and score scripts.

Read only public language, predicted landmarks and optional local visual
similarity. Return semantic laterality and several matched ablations. No
legacy owner category, part label, option positions or annotated boxes.
"""
from dataclasses import dataclass
import re
import numpy as np


@dataclass(frozen=True)
class Body:
    part: str
    species: str
    restrict: str
    rule: str
    negate: bool
    subject: str
    four: bool
    text: str


ANIMALS = ('animal dog cat doggie kitten puppy tiger leopard lion cow cattle bull sheep goat '
           'horse pony donkey buffalo zebra deer giraffe elephant bear panda pig mouse rat '
           'antelope penguin otter hedgehog crocodile rabbit bunny chicken owl bird eagle duck hen gorilla gibbon chimpanzee monkey fox wolf '
           'kangaroo parrot koala squirrel pet lamb rhino camel seal cheetah stag calf ox').split()
PARTS = r'\b(hand|foot|feet|leg|eye|ear|wrist|arm|paw|hoof|hooves|limb|knee|claw)s?\b'


def option(s):
    t = re.sub(r'^[A-D]\s*[.)]\s*', '', s.strip()).lower().replace('rear','hind')
    return t.removesuffix(' leg')


def swap(text):
    def other(m):
        s = 'left' if m[0].lower() == 'right' else 'right'
        return s.capitalize() if m[0][0].isupper() else s
    return re.sub(r'\b(?:left|right)\b',other,text,flags=re.I)


def parse(question, vocabulary):
    q = ' '.join(question.lower().replace('’', "'").split())
    names = frozenset(option(s) for s in vocabulary)
    if names not in ({'left','right'},{'left front','right front','left hind','right hind'}):
        raise ValueError('unexpected body vocabulary')
    four = len(names) == 4
    stem = q.split('which')[-1]
    part = re.search(PARTS,stem)
    if not part:
        raise ValueError(stem)
    name = {'hooves':'hoof','feet':'foot'}.get(part[1],part[1])
    animal = (four or name in ('paw','hoof','limb','claw') or
              (name not in ('hand','wrist','arm') and bool(set(re.findall('[a-z]+',q)).intersection(ANIMALS))))
    subject = re.search(r'\b(?:on|at|to) the (left|right)\b',q)
    restrict = re.search(r'\b(front|hind|rear) (?:leg|paw|foot|hoof|hooves|limb)',stem)
    rule = 'patch'
    if re.search(r'\b(?:shown|visible|hidden|missing|covered)\b|only one', q):
        rule = 'visibility'
    elif name == 'eye' and not animal and re.search(r'\b(open|closed|shut)\b',q):
        rule = 'closed' if re.search(r'\b(closed|shut)\b',q) else 'open'
    elif re.search(r'\b(bent|bending|straight|straightened)\b',q):
        rule = 'straight' if 'straight' in q else 'bent'
    elif re.search(r'\b(rais\w+|lift\w+|suspended|higher|high|holding up|off the ground|in the air)\b',q):
        rule = 'high'
    elif re.search(r'\b(rearmost|backward|backwards|rear end|furthest back|farthest back)\b',q):
        rule = 'back'
    elif re.search(r'\b(forward|forwards|frontmost|front end|most in front)\b',q):
        rule = 'forward'
    elif re.search(r'\b(ground|floor|ice|lower|supporting|touching the water)\b',q):
        rule = 'low'
    negate = bool(re.search(r"\b(not|isn't|doesn't|isnt|without|hidden|missing|covered)\b",q))
    return Body(name,'animal' if animal else 'human',
                restrict[1].replace('rear','hind') if restrict else '',rule,negate,
                subject[1] if subject else '',four,q)


def region(req, size):
    w,h = size
    if req.subject == 'left':
        return [0,0,round(.66*w),h]
    if req.subject == 'right':
        return [w-round(.66*w),0,w,h]
    return [0,0,w,h]


def joint_sets(req):
    if req.species == 'animal':
        if req.part in ('eye','ear'):
            return [('left',(0,)),('right',(1,))]
        groups = [('left front',(5,6,7)),('right front',(8,9,10)),
                  ('left hind',(11,12,13)),('right hind',(14,15,16))]
        return [(name,idx) for name,idx in groups if not req.restrict or name.endswith(req.restrict)]
    if req.part in ('eye','ear'):
        start = 1 if req.part == 'eye' else 3
        return [('left',(start,)),('right',(start+1,))]
    start = 5 if req.part in ('hand','arm','wrist') else 11
    return [(side,(start+j,start+j+2,start+j+4)) for j,side in enumerate(('left','right'))]


def eyelid(points,center):
    lids = [points[i:i+6,:2] for i in (59,65)]
    xy = min(lids,key=lambda a:np.linalg.norm(a.mean(0)-center))
    return float((np.linalg.norm(xy[1]-xy[5])+np.linalg.norm(xy[2]-xy[4])) /
                 max(2*np.linalg.norm(xy[0]-xy[3]),1.))


def candidates(req, landmarks, size):
    points = np.asarray(landmarks,dtype=float)
    human = req.species == 'human'
    if points.shape != ((133,3) if human else (17,3)) or not np.isfinite(points).all():
        raise ValueError('invalid pose')
    w,h = size
    result = []
    for side, indices in joint_sets(req):
        pts = points[list(indices)]
        end = pts[-1,:2]
        if req.part=='knee' and len(indices)==3:
            end = pts[1,:2]
        x,y = map(float,end)
        confidence = float(pts[-1,2] if req.part != 'knee' else pts[1,2])
        if confidence < .05 or not (0<=x<w and 0<=y<h):
            continue
        score = confidence
        if req.rule in ('high','low'):
            score = y/h * (1 if req.rule=='low' else -1)
        elif req.rule in ('bent','straight') and len(indices)==3:
            a,b = pts[[0,2],:2]-pts[1,:2]
            score = float(a@b/max(np.linalg.norm(a)*np.linalg.norm(b),1e-6))
            score *= 1 if req.rule=='bent' else -1
        elif req.rule in ('open','closed'):
            score = eyelid(points,end)*(1 if req.rule=='open' else -1)
        elif req.rule in ('forward','back'):
            dx = (points[0,0]-points[[11,12],0].mean()) if human else points[2,0]-points[4,0]
            score = x/w * (1 if dx>=0 else -1) * (1 if req.rule=='forward' else -1)
        result.append(dict(joint=side,x=x,y=y,confidence=confidence,geometry=score))
    return result


def patch_box(req, item, size):
    radius = max(12,round(max(size)*(.13 if req.part in ('ear','eye') else .22)))
    x,y = round(item['x']),round(item['y'])
    return x-radius,y-radius,x+radius,y+radius


def decide(req, items, size, method):
    if not items:
        return None
    def value(p):
        if method=='confidence' or (method=='geometry' and req.rule=='patch'):
            return p['confidence']
        visual = method=='patch' or (method in ('hybrid','screen') and req.rule=='patch')
        return p['similarity' if visual else 'geometry'] * (-1 if req.negate else 1)
    scores = [value(p) for p in items]
    if scores.count(max(scores)) > 1:
        return None
    chosen = items[int(np.argmax(scores))]
    side = chosen['joint'].split()[0]
    if method=='screen':
        side = 'left' if chosen['x'] < size[0]/2 else 'right'
    return side+(' '+chosen['joint'].split()[1] if req.four else '')
