"""S3c natural-image geometric tools. Called by v4_s3c_natural with public
language, unordered choice vocabulary when required, decoded pixels, and
verified depth or detections. Results are semantic strings, never option IDs.
"""
from dataclasses import dataclass
import math
import re

import cv2
import numpy as np

from mirrorframe.verification_v4 import iou


@dataclass(frozen=True)
class Query:
    tool: str
    nouns: tuple = ()
    predicate: str = ''
    marked: bool = False


PREDICATES = ('at the right side of|at the left side of|on the right side of|on the left side of|'
              'right of|left of|in front of|at the back of|behind|beneath|under|below|above|over|'
              'on top of|on|facing away from|facing|parallel to|perpendicular to|opposite to|'
              'far away from|far from|away from|next to|alongside|beside|by|touching|surrounding|'
              'outside|inside|in|contain|consist of|a part of|with')


def parse(question, vocabulary):
    q = ' '.join(question.lower().split())
    if 'camera moving left or right' in q:
        return Query('motion')
    if q == 'which point is closer to the camera?':
        return Query('points', ('point A', 'point B'))
    if 'highlighted by a red box' in q and 'closer' in q:
        m = re.search(r', the (.*?) \(highlighted by a (\w+) box\) or the (.*?) '
                      r'\(highlighted by a (\w+) box\)\?$', q)
        if m and (m[2], m[4]) in [('blue', 'green'), ('red', 'blue')]:
            return Query('depth' if m[2] == 'red' else 'distance', (m[1], m[3]))
    if 'located with respect to' in q:
        marked = '(annotated by the red box)' in q
        m = re.search(r'where is the (.*?) located with respect to the (.*?)\?$',
                      q.replace(' (annotated by the red box)', ''))
        axes = {frozenset(['left', 'right']): 'x', frozenset(['above', 'below']): 'y'}
        if m and frozenset(vocabulary) in axes:
            return Query('direction', m.groups(), axes[frozenset(vocabulary)], marked)
    m = re.fullmatch(r'(?:is|does) the (.+?) ('+PREDICATES+r') the (.+?)\?', q)
    if m:
        return Query('predicate', (m[1], m[3]), m[2])
    return Query('unsupported')


def color_box(rgb, channel):
    """Rank color components by rectangular border support and empty interior."""
    planes = rgb.astype(np.int16).transpose(2, 0, 1)
    a = planes[channel]
    mask = (a > 130) & (a-np.maximum(planes[(channel+1)%3], planes[(channel+2)%3]) > 66)
    joined = cv2.morphologyEx(mask.astype('uint8'), cv2.MORPH_CLOSE, np.ones((3, 3), 'uint8'))
    stats = cv2.connectedComponentsWithStats(joined)[2]
    best = None
    for x, y, w, h, area in stats[1:]:
        if min(w, h) < 7 or area < 30:
            continue
        region = mask[y:y+h, x:x+w]
        t = min(7, max(2, min(h, w)//4))
        edge = [region[:t].any(0), region[-t:].any(0),
                region[:, :t].any(1), region[:, -t:].any(1)]
        support = np.mean([s.mean() for s in edge])
        if support < .52:
            continue
        interior = region[t:-t, t:-t]
        quality = support - .45 * float(interior.mean()) + .05 * math.log(w+h)
        if best is None or quality > best[0]:
            best = quality, [int(x), int(y), int(x+w), int(y+h)]
    return None if best is None else best[1]


def midpoint(box):
    return np.mean(np.asarray(box, dtype=float).reshape(2, 2), axis=0)


def metric(box, depth, focal):
    """Median depth away from the painted edges, unprojected at box center."""
    x0, y0, x1, y1 = box
    h, w = depth.shape
    u, v = midpoint(box)
    xx, yy = int(.27*(x1-x0)), int(.27*(y1-y0))
    z = depth[y0+yy:y1-yy, x0+xx:x1-xx]
    z = z[np.isfinite(z) & (z > 0)]
    if not len(z) or not np.isfinite(focal) or focal <= 0:
        return None
    return np.array([(u-w/2)/focal, (v-h/2)/focal, 1.]) * float(np.median(z))


def choose(labels, values):
    a, b = values
    if not np.isfinite([a, b]).all() or abs(a-b) < 1e-8:
        return None
    return labels[int(b < a)]


def ranges(query, rgb, depth, focal):
    channels = (0, 2) if query.tool == 'depth' else (0, 2, 1)
    boxes = [color_box(rgb, c) for c in channels]
    if any(b is None for b in boxes):
        return None, None, 'missing_color'
    points = [metric(b, depth, focal) for b in boxes]
    if query.tool == 'depth':
        size = [-(x1-x0)*(y1-y0) for x0, y0, x1, y1 in boxes]
        control = choose(query.nouns, size)
    else:
        xy = [midpoint(b) for b in boxes]
        control = choose(query.nouns, [np.linalg.norm(v-xy[0]) for v in xy[1:]])
    if any(p is None for p in points):
        return None, control, 'missing_depth'
    if query.tool == 'depth':
        d = [p[2] for p in points]
    else:
        d = [np.linalg.norm(v-points[0]) for v in points[1:]]
    return choose(query.nouns, d), control, 'range'


def match_pair(query, cache, marked_box=None):
    def detections(name):
        return [cache['objects'][i] for i in cache['detections'].get(name, [])[:3]]
    a, b = map(detections, query.nouns)
    if marked_box is not None:
        a = [dict(box=marked_box, score=1.)]
    candidates = [(x, y) for x in a for y in b if iou(x['box'], y['box']) < .95]
    return max(candidates, key=lambda pair: pair[0]['score']*pair[1]['score'], default=None)


def axis_answer(a, b, axis):
    labels = ('left', 'right') if axis == 'x' else ('above', 'below')
    return choose(labels, [midpoint(x['box'])[int(axis == 'y')] for x in (a, b)])


def relation(query, rgb, cache):
    raw = match_pair(query, cache)
    baseline = axis_answer(*raw, query.predicate) if raw else None
    if not query.marked:
        return baseline, baseline, 'box_centers'
    red = color_box(rgb, 0)
    bound = match_pair(query, cache, red) if red else None
    if not bound:
        return baseline, baseline, 'unmarked_fallback'
    return axis_answer(*bound, query.predicate), baseline, 'red_binding'


def printed_points(cache):
    pair = match_pair(Query('points', ('point A', 'point B')), cache)
    if not pair:
        return None, None, 'missing_glyph'
    answers = ['a is closer', 'b is closer']
    return (choose(answers, [a['p'][2] for a in pair]),
            choose(answers, [-midpoint(a['box'])[1] for a in pair]), 'point_depth')


def predicate(query, cache):
    pair = match_pair(query, cache)
    if not pair:
        return None, None, 'missing_objects'
    a, b = pair
    ax, ay, ar, ab = a['box']
    bx, by, br, bb = b['box']
    w, h = cache['size']
    dx, dy = midpoint(a['box']) - midpoint(b['box'])
    p = query.predicate
    gap = math.hypot(max(0, ax-br, bx-ar)/w, max(0, ay-bb, by-ab)/h)
    overlap = max(0, min(ar, br)-max(ax, bx))*max(0, min(ab, bb)-max(ay, by))
    cover_a = overlap/max((ar-ax)*(ab-ay), 1.)
    cover_b = overlap/max((br-bx)*(bb-by), 1.)
    if 'left' in p or 'right' in p:
        yes = dx < 0 if 'left' in p else dx > 0
    elif p in ('beneath', 'under', 'below', 'above', 'over', 'on top of', 'on'):
        yes = dy > 0 if p in ('beneath', 'under', 'below') else dy < 0
    elif p in ('behind', 'in front of', 'at the back of'):
        yes = a['p'][2] < b['p'][2] if p == 'in front of' else a['p'][2] > b['p'][2]
    elif p in ('in', 'inside', 'a part of', 'outside'):
        yes = cover_a < .2 if p == 'outside' else cover_a > .6
    elif p in ('contain', 'surrounding', 'consist of'):
        yes = cover_b > .6
    elif p in ('facing', 'facing away from', 'parallel to', 'perpendicular to', 'opposite to'):
        required = [a] if p.startswith('facing') else pair
        if any((obj.get('oa') or {}).get('azimuth_deg') is None for obj in required):
            return None, None, 'missing_heading'
        def heading(obj):
            angle = math.radians(obj['oa']['azimuth_deg'])
            return np.array([-math.sin(angle), -math.cos(angle)])
        if p.startswith('facing'):
            v = (np.array(b['p']) - a['p'])[[0, 2]]
            cosine = heading(a) @ v / max(1e-8, np.linalg.norm(v))
            yes = cosine > .5 if p == 'facing' else cosine < -.5
        else:
            cosine = heading(a) @ heading(b)
            yes = {'parallel to': abs(cosine) > .7, 'perpendicular to': abs(cosine) < .5,
                   'opposite to': cosine < -.7}[p]
    elif p in ('away from', 'far from', 'far away from'):
        yes = gap > .15
    else:
        yes = gap < (.025 if p == 'touching' else .15)
    return ('yes' if yes else 'no'), None, 'predicate_proxy'


def motion(images):
    """Estimate camera translation sign from robust horizontal background flow."""
    sift = cv2.SIFT_create(nfeatures=900)
    def features(im):
        gray = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)
        return sift.detectAndCompute(cv2.resize(gray, (512, 384)), None)
    (p, dp), (q, dq) = map(features, images)
    if dp is None or dq is None or len(dq) < 2:
        return None, None, 'no_keypoints'
    matches = [m for m, n in cv2.BFMatcher().knnMatch(dp, dq, k=2) if m.distance < .76*n.distance]
    if len(matches) < 4:
        return None, None, 'insufficient_matches'
    x = np.float32([p[m.queryIdx].pt for m in matches])
    y = np.float32([q[m.trainIdx].pt for m in matches])
    matrix, mask = cv2.estimateAffinePartial2D(x, y, method=cv2.RANSAC, ransacReprojThreshold=5)
    shift = np.median(y[:, 0]-x[:, 0])
    def direction(displacement):
        return 'left' if displacement > 0 else 'right' if displacement < 0 else None
    if matrix is None or mask.sum() < 4:
        return direction(shift), direction(shift), 'median_flow'
    return direction(matrix[0] @ [256, 192, 1]-256), direction(shift), 'affine_flow'
