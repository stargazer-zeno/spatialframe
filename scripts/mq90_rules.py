"""Evaluate fixed person-to-box and box-to-wrist rules on tuples of coordinates.

Called by mq90_inputs with only the permitted points, rectangles and route.
Zero means keep the archived answer. Anatomical left is -1, right is +1.
"""
from math import dist

from mq23_join import iou
from mq44_actors import cost, center


def vote(points, obj):
    if obj is None:
        return 0
    a, b = (cost(p, obj) for p in points)
    return int(b < a) - int(a < b)


def alternatives(person, points, boxes):
    """Select P and U without seeing the privileged target index."""
    distances = [dist(center(person), center(b)) for b in boxes]
    nearest = [i for i, d in enumerate(distances) if d == min(distances)]
    votes = [vote(points, b) for b in boxes]
    p = votes[nearest[0]] if len(nearest) == 1 else 0
    u = votes[0] if len(set(votes)) == 1 else 0
    return p, u, votes


def decide(person, points, pool, obj, paired):
    boxes = sorted(set(pool))
    if obj is not None and obj not in boxes:
        raise ValueError("target outside candidate pool")
    far = [i for i, b in enumerate(boxes) if obj is not None and iou(obj, b) < .5]
    result = dict(boxes=len(boxes), linked=obj is not None, far=bool(far),
                  opposite=False, split=False, T=0, P=0, U=0)
    if paired and obj is not None:
        p, u, votes = alternatives(person, points, boxes)
        t = vote(points, obj)
        result.update(T=t, P=p, U=u, split={-1, 1} <= set(votes),
                      opposite=bool(t and any(votes[i] == -t for i in far)))
    return result
