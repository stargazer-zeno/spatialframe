"""Fixed two-person assignment rules used by mq154_score, before loading targets.

Inputs are ordered detection boxes and two independent person queries only.
Each result gives two candidate indexes, with None for unresolved slots.
"""
from itertools import permutations
from math import dist

from mq32_subject import area, center, intersect
from mq77_policy import require

METHODS = ("first", "nearest", "cover", "horizontal", "joint")
EMPTY = None, None


def unique(items, key):
    values = [(key(item), item) for item in items]
    if not values:
        return None
    best = max(score for score, _ in values)
    return consensus([item for score, item in values if score == best])


def consensus(items):
    return items[0] if items and all(x == items[0] for x in items) else None


def select(people, boxes):
    require(len(people) <= 2 and all(area(b) > 0 for b in [*people, *boxes]), "geometry")
    if len(people) != 2 or not boxes:
        return dict.fromkeys(METHODS, EMPTY)
    slots = range(len(boxes))
    values = [[(intersect(p, b)/area(b), -dist(center(p), center(b)))
               for b in boxes] for p in people]
    independent = tuple(unique(slots, row.__getitem__) for row in values)
    nearest = tuple(unique(slots, lambda i: row[i][1]) for row in values)
    horiz = joint = EMPTY
    if len(boxes) >= 2:
        a, b = [center(p)[0] for p in people]
        x, y = [center(p)[0] for p in boxes[:2]]
        if a != b and x != y:
            horiz = (0, 1) if (a < b) == (x < y) else (1, 0)
        scored = [(tuple(u+v for u, v in zip(values[0][i], values[1][j])), (i, j))
                  for i, j in permutations(slots, 2)]
        best = max(score for score, _ in scored)
        ties = [pair for score, pair in scored if score == best]
        joint = tuple(consensus(seq) for seq in zip(*ties))
    return dict(first=(0, 0), nearest=nearest, cover=independent, horizontal=horiz, joint=joint)
