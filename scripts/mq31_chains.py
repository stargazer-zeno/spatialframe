"""Anonymous MirrorQA markers for one resolved subject, used by mq31_audit.

extract converts RTMW or Halpe points to named chains. locate returns a public
screen-ordered pair and private metadata. Only pass the pair to views.
"""
import math
import re

from mq8_vlm import tag

FRACTIONS = (.5, .25, .75, 0., 1.)
PARTS = ("foot", "leg")


def extract(joints, size, layout):
    """Return bilateral pairs in anatomical order. Missing points stay missing."""
    n = {"coco133": 133, "halpe136": 136}[layout]
    w, h = size
    if len(joints) != n or not (w > 0 and h > 0):
        raise ValueError("pose dimensions")

    def point(i):
        x, y, s = joints[i]
        if not all(map(math.isfinite, (x, y, s))):
            raise ValueError("nonfinite joint")
        ok = s >= .5 if n == 133 else s == 2
        return (float(x), float(y)) if ok and 0 <= x < w and 0 <= y < h else None

    def distal(i, k):
        return point(17 + i*3 + k if n == 133 else 20 + k*2 + i)

    def toe(i):
        tips = [p for p in (distal(i, 0), distal(i, 1)) if p]
        return tuple(sum(a)/len(a) for a in zip(*tips)) if tips else None

    return dict(hip=(point(11), point(12)), knee=(point(13), point(14)),
                ankle=(point(15), point(16)), heel=(distal(0, 2), distal(1, 2)),
                toe=(toe(0), toe(1)))


def endpoints(body, part):
    first, last = {"leg": ("knee", "ankle"), "foot": ("heel", "toe")}[part]
    return body[first], body[last]


def separate(points, size):
    a, b = points
    return bool(a and b and a[0] != b[0] and
                math.dist(a, b) >= max(8., .035*min(size)))


def side_margin(points, pair):
    """Distances to bisector in pixels. Both inputs are anatomically ordered."""
    l, r = points
    dx, dy = r[0]-l[0], r[1]-l[1]
    scale = math.hypot(dx, dy)
    cx, cy = (l[0]+r[0])*.5, (l[1]+r[1])*.5
    return min(sign*((p[0]-cx)*dx+(p[1]-cy)*dy)/scale
               for p, sign in zip(pair, (-1, 1)))


def select(body, size, part, policy):
    """Return points in anatomical order, fraction and endpoint margin."""
    start, end = endpoints(body, part)
    complete = all(start + end)
    if policy == "ankle":
        pts = body["ankle"]
        margin = None
        if not separate(pts, size):
            return None
        if complete:
            margin = min(side_margin(pts, pair) for pair in (start, end))
        return pts, None, margin
    choices = {"middle": (.5,), "margin": FRACTIONS}[policy]
    best = None
    if complete:
        for t in choices:
            pts = tuple(tuple((1-t)*u+t*v for u, v in zip(a, b))
                        for a, b in zip(start, end))
            if separate(pts, size):
                m = min(side_margin(pts, pair) for pair in (start, end))
                if best is None or m > best[2] + 1e-9:
                    best = pts, t, m
    return best


def order(start, end):
    if not all(start + end):
        return "missing"
    a, b = [left[0]-right[0] for left, right in (start, end)]
    if not a*b:
        return "tie"
    return "reverse" if a*b < 0 else "same"


def locate(people, size, part, policy, *, resolved):
    """Call only after subject selection. A raw full-frame pose is not proof."""
    if part not in PARTS or policy not in ("ankle", "middle", "margin"):
        raise ValueError("unknown task")
    if len(people) != 1 or resolved is not True:
        return (), {"reason": "no_subject" if not people else "ambiguous"}
    body, = people
    status = order(*endpoints(body, part))
    result = select(body, size, part, policy)
    if result is None:
        return (), dict(reason="missing" if status == "missing" and policy != "ankle"
                        else "no_pair", order=status)
    pts, t, m = result
    left = int(pts[0][0] > pts[1][0])
    return (pts[left], pts[1-left]), dict(reason="ok", order=status,
                                         fraction=t, margin=m, left_index=left)


def prompt(question, part):
    if (part not in PARTS or not re.match(r"^which "+part+r"\b", question, re.I)
            or "\n" in question or "\r" in question):
        raise ValueError("unexpected question")
    return (question + "\nIdentify the " + part +
            " by the color of the ring on it. Respond with a single color word.")


def views(image, question, part, points):
    """Emit the MQ8 red/blue pair only. Empty means fall back to H."""
    if not points:
        return
    if not separate(points, image.size) or points[0][0] >= points[1][0] or not all(
            0 <= v < limit for p in points for v, limit in zip(p, image.size)):
        raise ValueError("invalid public markers")
    text = prompt(question, part)
    for swap in (0, 1):
        yield tag(image, points, swap), text, swap
