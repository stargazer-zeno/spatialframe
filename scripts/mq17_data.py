"""Build target-blind matched occlusions on existing MQ8, MQ9 and MQ16 inputs.

Usage: python -B scripts/mq17_data.py MQ8 MQ9 MQ16 NEW_PLAN.
No QA targets, camera metadata or anatomical side fields enter the plan.
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path

from PIL import Image
from mq8_data import checked, digest, dump, pair, POSE_SHA
from mq8_vlm import tag
from mq12_frame import PROMPTS, SUFFIX
from mq16_features import prompt

SEED = 20261226
DIRECTIONS = [(1,0), (0,1), (-1,0), (0,-1), (1,1), (-1,1), (-1,-1), (1,-1)]


def check(ok, why):
    if not ok:
        raise ValueError(why)


def box(p, side, size):
    return tuple(max(0, min(d-side, round(t - side/2))) for t, d in zip(p, size)) + (side,)


def separate(a, b):
    return any(a[k]+a[2] <= b[k] or b[k]+b[2] <= a[k] for k in (0,1))


def inside(p, b):
    return all(b[k] <= p[k] < b[k]+b[2] for k in (0,1))


def match(p, size, keep, side, key):
    """Two non-overlapping masks in different forward passes, equal area."""
    actual = box(p, side, size)
    x,y,_ = actual
    phase = int(sha256((str(SEED)+key).encode()).hexdigest()[:8], 16) % 8
    for dist in (side, 2*side, 3*side):
        for dx,dy in DIRECTIONS[phase:] + DIRECTIONS[:phase]:
            ref = (x+dist*dx, y+dist*dy, side)
            if all(0 <= ref[k] <= size[k]-side for k in (0,1)) and all(
                    separate(ref, other) for other in [actual, *keep]):
                return [actual, ref]
    raise ValueError('no control square')


def design(points, size, key, joints=None):
    """Both candidates receive the same square size. Sort by image x only."""
    check(len(points)==2 and points[0][0]<points[1][0] and min(size)>24 and
          all(0<=p[0]<size[0] and 0<=p[1]<size[1] for p in points), 'palm positions')
    gap = max(abs(a-b) for a,b in zip(*points))
    side = max(1, min(round(.12*min(size)), int(.8*gap)))
    palms = [box(p,side,size) for p in points]
    if any(inside(points[1-i], palms[i]) for i in range(2)):
        return {}, 'mixed_palms'
    reason = 'no_elbow'
    arms = []
    if joints is not None:
        active = joints[7:11]
        if all(s>=.5 and 0<=x<size[0] and 0<=y<size[1] for x,y,s in active):
            # The assignment is determined by the two candidate locations.
            # The original hand labels and left_index are never forwarded.
            from mq8_data import candidate
            centers = [candidate(joints,i,*size) for i in (0,1)]
            order = sorted(range(2),key=lambda i:centers[i][0])
            check([centers[i] for i in order] == points, 'palm alignment')
            loc = [tuple(.65*joints[7+i][d] + .35*joints[9+i][d] for d in (0,1)) for i in order]
            proposed = [box(p,side,size) for p in loc]
            if any(inside(p,b) for b in proposed for p in points) or not separate(*proposed):
                reason = 'arm_center_overlap'
            else:
                arms = loc
                reason = 'ok'
        else:
            reason = 'joint_filter'
    protected = palms+[box(p,side,size) for p in arms]
    masks = {}
    for name, loc in [('hand',points), ('arm',arms)]:
        for i, p in enumerate(loc):
            b, c = match(p, size, protected, side, key+name+str(i))
            masks[name+str(i)] = b
            masks[name+'_ref'+str(i)] = c
    return masks, reason


def file_info(p):
    check(digest(Path(p['image']))==p['sha'],'image digest')
    with Image.open(p['image']) as image:
        size=image.size
        image.verify()
    return size


def population(m, v, a):
    plan = a/'plan'
    strict = checked(plan,'public.jsonl','seal.json')
    ix = checked(plan,'index.jsonl','seal.json')
    lookup = {r['id']:q for r,q in zip(ix,strict) if r['part']=='hand'}
    check(len(lookup)==324,'source population')
    pub = checked(m,'public.jsonl','inputs.seal.json')
    reg = checked(m,'regions.jsonl','pose.seal.json')
    teacher = checked(m,'teacher.jsonl','pose.seal.json')
    meta=json.loads((m/'pose.seal.json').read_bytes())
    check(len(pub)==len(reg)==len(teacher)==264 and meta['weight']==POSE_SHA
          and meta['inputs']==digest(m/'inputs.seal.json'),'pose provenance')
    reasons = Counter()
    rows = []
    for r,p,t in zip(pub,reg,teacher):
        check(r['id']==p['id']==t['id'],'MQ8 ordering')
        if r['id'] not in lookup:
            reasons['outside']+=1
            continue
        q=lookup[r['id']]
        check(all(q[k]==r[k] for k in ('sha','question','options')), 'question alignment')
        if not p['points']:
            reasons['no_pair']+=1
            continue
        size=file_info(r)
        check(list(size)==t['size'] and pair(t['joints'],*size)[0]==p['points'], 'pose replay')
        masks,why=design(p['points'],size,r['sha'],t['joints'])
        reasons[why]+=1
        if masks:
            rows.append(dict(group='mirror', image=r['image'],sha=r['sha'],points=p['points'],
                             text=[prompt(q,k) for k in ('native','swap')], masks=masks))
    check(sum(reasons.values())==264 and reasons['outside']==24 and reasons['no_pair']==56,
          'intersection')
    for group,n in [('fixed',76), ('pilot',304)]:
        pics = checked(v/group,'public.jsonl','inputs.seal.json')
        regions = checked(v/group,'regions.jsonl','pose.seal.json')
        check(len(pics)==len(regions)==n,'frame count')
        for r,p in zip(pics,regions):
            check(r['id']==p['id'], 'GigaHands alignment')
            masks,_=design(p['points'],file_info(r),r['sha'])
            check(len(masks)==4, 'ambiguous palm box')
            rows.append(dict(group=group,image=r['image'],sha=r['sha'],points=p['points'],
                             text=[PROMPTS['body']+SUFFIX]*2,masks=masks))
    check(len({r['sha'] for r in rows})==len(rows),'image overlap')
    return rows, dict(reasons)


def prepare(m, v, a, out):
    rows,reasons=population(m,v,a)
    out.mkdir()
    with (out/'items.jsonl').open('x') as f:
        for r in rows:
            print(json.dumps(r,sort_keys=True,allow_nan=False),file=f)
    counts = Counter()
    for r in rows:
        counts[r['group']]+=2*(1+len(r['masks']))
    meta = dict(files={'items.jsonl':digest(out/'items.jsonl')}, n=len(rows),
                contexts=dict(counts), reasons=reasons, seed=SEED, code=digest(Path(__file__)))
    dump(out/'seal.json',meta)
    print(meta)


def render(rows):
    """Produce original and occluded independent prompts. Repaint rings last."""
    for i,r in enumerate(rows):
        check(digest(Path(r['image']))==r['sha'],'input changed')
        with Image.open(r['image']) as im:
            photo=im.convert('RGB')
        for name in ['original',*sorted(r['masks'])]:
            im=photo
            if name!='original':
                x,y,d=r['masks'][name]
                im=photo.copy()
                im.paste((128,128,128),(x,y,x+d,y+d))
            for j in range(2):
                image=im if r['group']=='mirror' else tag(im,r['points'],j)
                yield (i,name,j), r['text'][j], image


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for field in ('teacher','views','body','plan'):
        parser.add_argument(field,type=Path)
    args=parser.parse_args()
    prepare(args.teacher,args.views,args.body,args.plan)
