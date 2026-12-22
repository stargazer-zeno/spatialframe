"""Match scene query roles to S3d boxes before measuring orientation.

Called by v4_s3d_heading and scene replay. Return per-noun indices under
independent or joint assignment and deduplicate the necessary crop requests.
"""
from itertools import product
from math import prod
from mirrorframe.verification_v4 import iou


def bind(names, detections, distinct=True):
    choices = [detections[name] for name in names]
    if not all(choices):
        return None
    if not distinct:
        return (0,)*len(names)
    best = None
    for indices in product(*(range(len(c)) for c in choices)):
        obj = [c[i] for c,i in zip(choices,indices)]
        if any(iou(a['box'],b['box']) >= .75 for i,a in enumerate(obj) for b in obj[:i]):
            continue
        score = prod(o['score'] for o in obj)
        if best is None or score > best[0]:
            best = score, indices
    return best[1] if best else None


def count_angles(task):
    return 2 if task in ('parallel','similar') else int(task in ('lateral','front','facing','view','side'))


def requested(queries, detections):
    wanted = set()
    for q in queries:
        n = count_angles(q['task'])
        if not n:
            continue
        names = q['actors']
        for distinct in (True, False):
            ids = bind(names, detections, distinct)
            if ids is not None:
                wanted.update(zip(names[:n], ids[:n]))
    return sorted(wanted)
