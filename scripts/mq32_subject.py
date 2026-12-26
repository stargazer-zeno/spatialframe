"""Subject proposals for MQ32. No images, QA answers or identified body joints.

route(question) produces a cue type and optional object name. propose consumes
an upstream filtered set of person boxes, returning a tentative box or None.
"""
import math
import re

from mq23_join import valid

POLICIES = ("largest", "central", "nearest", "overlap")
OBJECTS = {"football": "sports_ball", "umbrella": "umbrella", "dog": "dog",
           "frisbee": "frisbee", "baseball bat": "baseball_bat", "bag": "bag"}


def route(question):
    q = question.lower().strip()
    if not re.fullmatch(r"which (foot|leg) [^\n\r?]+\?", q):
        raise ValueError("expected a single original lower-limb question")
    if re.search(r"\bother\b", q):
        return "other", None
    if re.search(r"\b(number|jersey|wearing|shirt|coat|uniform|jacket|"
                 r"in (red|blue|white|orange|yellow))\b", q):
        return "attire", None
    if re.search(r"\b(frontmost|middle|center)\b", q):
        return "depth_or_center", None
    m = re.search(r"\b(leftmost|rightmost)\b", q)
    if m:
        return m[1], None
    m = re.search(r"\b(?:holding|carrying) the (football|umbrella|dog|frisbee|baseball bat|bag)\b", q)
    if m:
        return "holding", OBJECTS[m[1]]
    if re.search(r"\bskateboard(?:er|ing)?\b", q):
        return "board", "skateboard"
    if re.search(r"\bsurf(?:er|ing|board)\b", q):
        return "board", "surfboard"
    if re.search(r"\b(skiing|skier|board)\b", q):
        return "unclear_gear", None
    return "plain", None


def center(b):
    return (b[0]+b[2])/2, (b[1]+b[3])/2


def intersect(a, b):
    return max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))


def area(b):
    return (b[2]-b[0])*(b[3]-b[1])


def checked_boxes(boxes, size):
    if len(size) != 2 or not all(math.isfinite(v) and v > 0 for v in size):
        raise ValueError("image size")
    result = [tuple(b) for b in boxes]
    if any(len(b) != 4 or not valid(b, *size) for b in result):
        raise ValueError("invalid box")
    return result


def rank(people, size, method, obj=None):
    """Unique winner only. A tie never falls back to detector order."""
    people = checked_boxes(people, size)
    if not people:
        return None
    if method in ("nearest", "overlap"):
        if obj is None:
            return None
        obj, = checked_boxes([obj], size)
    def score(b):
        if method == "largest":
            return area(b)
        if method == "central":
            return -math.dist(center(b), (size[0]/2, size[1]/2))
        if method in ("leftmost", "rightmost"):
            return (-1 if method == "leftmost" else 1)*center(b)[0]
        if method not in ("nearest", "overlap"):
            raise ValueError("unknown method")
        d = -math.dist(center(b), center(obj))
        return d if method == "nearest" else (intersect(b, obj)/area(obj), d)
    scores = [score(b) for b in people]
    high = max(scores)
    return people[scores.index(high)] if scores.count(high) == 1 else None


def propose(question, people, size, objects, *, eligible):
    """objects maps detected classes to boxes. A proposal is not verification."""
    cue, noun = route(question)
    if eligible is not True:
        return None
    people = checked_boxes(people, size)
    if cue == "plain" and len(people) == 1:
        return people[0]
    if cue in ("leftmost", "rightmost") and len(people) >= 2:
        return rank(people, size, cue)
    if cue in ("board", "holding") and len(objects.get(noun, ())) == 1:
        return rank(people, size, "nearest", objects[noun][0])
    return None
