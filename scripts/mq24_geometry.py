"""Anonymous object-relative features for mq24_fit.py, using only geometry.

For each ordered wrist and its connected landmarks return geometric descriptors
and fixed-rule costs. No model or target fields are accepted by the encoder.
"""
import math
from collections import defaultdict
from hashlib import sha256

import numpy as np

EPS = 1e-10
WIDTHS = {"W": 10, "A": 9, "F": 10}
BLOCKS = ("W", "WA", "WF", "WAF")


def choose(value):
    """Positive contrast votes for the second candidate. -1 means abstention."""
    if not math.isfinite(value):
        raise ValueError("nonfinite contrast")
    return -1 if abs(value) <= EPS else int(value > 0)


def coord(p, box, scale):
    x, y = p
    a, b, u, v = box
    dx, dy = .5*(a+u)-x, .5*(b+v)-y
    d = math.hypot(dx, dy)
    edge = math.hypot(max(a-x, x-u, 0), max(b-y, y-v, 0))
    inside = int(edge == 0)
    signed = -min(x-a, u-x, y-b, v-y) if inside else edge
    diag = math.hypot(u-a, v-b)
    floor = .025*scale
    if min(scale, u-a, v-b) <= 0:
        raise ValueError("degenerate geometry")
    vals = [d/scale, edge/scale, abs(dx)/scale, abs(dy)/scale, inside, signed/scale,
            math.log1p(d/max(diag, floor)), math.log1p(edge/max(diag, floor)),
            math.log1p(abs(dx)/max(u-a, floor)), math.log1p(abs(dy)/max(v-b, floor))]
    return vals, (dx, dy), d, edge


def encode(arm, box, scale):
    p = arm["wrist"]
    wrist, (dx, dy), d, edge = coord(p, box, scale)
    fixed = dict(center=d, rectangle=edge, forward=d, backward=d, mean_hand=d,
                 nearest_dense=edge)
    axis = [0.]*WIDTHS["A"]
    cloud = [0.]*WIDTHS["F"]
    if arm["elbow"] is not None:
        ex, ey = arm["elbow"]
        x, y = p[0]-ex, p[1]-ey
        length = math.hypot(x, y)
        along = (dx*x+dy*y)/length
        off = abs(dx*y-dy*x)/length
        tip = (p[0]+.35*x, p[1]+.35*y)
        ahead, _, fixed["forward"], _ = coord(tip, box, scale)
        fixed["backward"] = math.hypot(dx+.35*x, dy+.35*y)
        axis = [along/max(d, EPS), along/scale, off/scale, max(-along, 0)/scale,
                math.hypot(off, min(along, 0))/scale, ahead[0], ahead[1], ahead[4], ahead[5]]
    if arm["dense"]:
        points = arm["dense"]
        mean = tuple(sum(xs)/len(points) for xs in zip(*points))
        hand, _, fixed["mean_hand"], _ = coord(mean, box, scale)
        entries = [coord(pt, box, scale) for pt in points]
        fixed["nearest_dense"] = min(r[3] for r in entries)
        centers, edges, within = [[r[0][i] for r in entries] for i in (0, 1, 4)]
        cloud = [hand[0], hand[1], hand[4], hand[5], min(centers), max(centers),
                 sum(centers)/len(points), min(edges), sum(edges)/len(points),
                 sum(within)/len(points)]
    return wrist+axis+cloud, fixed


def features(arms, box, scale):
    """Encode slots symmetrically. Rectangular ties use the wrist center rule."""
    (a, fa), (b, fb) = [encode(arm, box, scale) for arm in arms]
    fixed = {k: choose(fa[k]-fb[k]) for k in fa}
    fixed["rect_center"] = fixed["center"] if fixed["rectangle"] < 0 else fixed["rectangle"]
    if fixed["nearest_dense"] < 0:
        fixed["nearest_dense"] = fixed["center"]
    return np.array([a, b]), fixed


def exchange(arms, key):
    """Exchange offsets, leaving the two wrist locations fixed."""
    result = []
    for arm, other in zip(arms, reversed(arms)):
        def move(p):
            return [(x-y)+z for x, y, z in zip(p, other["wrist"], arm["wrist"])]
        if key == "elbow":
            change = move(other[key]) if other[key] is not None else None
        elif key == "dense":
            change = [move(pt) for pt in other[key]]
        else:
            raise ValueError("invalid intervention")
        result.append({**arm, key: change})
    return result


def mismatches(rows, seed):
    """Maximal number of unique same-noun assignments to a different photo.

    Sort by photo blocks. Remove excess entries from a majority block, then
    rotate by the largest block size. No single block can exceed half.
    """
    groups = defaultdict(lambda: defaultdict(list))
    for i, r in enumerate(rows):
        groups[r["name"]][r["photo"]].append(i)
    pairs = {}
    for noun, group in groups.items():
        def order(key):
            return sha256(f"{seed}:{noun}:{key}".encode()).digest()
        blocks = [group[k] for k in sorted(group, key=order)]
        big = max(blocks, key=len)
        keep = sum(map(len, blocks))-len(big)
        if not keep:
            continue
        del big[keep:]
        shift = max(map(len, blocks))
        flat = [i for block in blocks for i in block]
        for i, j in zip(flat, flat[shift:]+flat[:shift]):
            assert rows[i]["photo"] != rows[j]["photo"]
            pairs[i] = j
    assert set(pairs) == set(pairs.values())
    return pairs


def design(rows, seed, perturb):
    pairs = mismatches(rows, seed) if perturb else {}
    matrices = defaultdict(list)
    fixed = []
    for i, r in enumerate(rows):
        arms, box, s = r["arms"], r["obj"], r["scale"]
        base, control = features(arms, box, s)
        matrices["slots"].append(base.ravel())
        fixed.append(dict(control, screen0=0, screen1=1))
        w, h = r["size"]
        a, b = [[p["wrist"][0]/w, p["wrist"][1]/h] for p in arms]
        matrices["screen"].append([1., *a, *b, abs(b[0]-.5)-abs(a[0]-.5),
                                    abs(b[1]-.5)-abs(a[1]-.5)])
        if perturb:
            delta = .5*(box[2]-box[0])
            swapped = box
            if i in pairs:
                t = rows[pairs[i]]
                swapped = [v*dim/other for v, dim, other in zip(t["obj"], [w, h]*2, t["size"]*2)]
            for key, pair, region in [
                    ("swap_arm", exchange(arms, "elbow"), box),
                    ("swap_dense", exchange(arms, "dense"), box),
                    ("whole", arms, [0, 0, w, h]),
                    ("wrong", arms, swapped),
                    ("plus", arms, [x+y for x, y in zip(box, [delta, 0]*2)]),
                    ("minus", arms, [x-y for x, y in zip(box, [delta, 0]*2)])]:
                vec, _ = features(pair, region, s)
                matrices[key].append(vec[1]-vec[0])
    x = {k: np.asarray(v) for k, v in matrices.items()}
    parts = x["slots"].reshape(len(rows), 2, sum(WIDTHS.values()))
    diff = parts[:, 1]-parts[:, 0]
    blocks = dict(zip(WIDTHS, np.split(diff, np.cumsum(list(WIDTHS.values()))[:-1], axis=1)))
    for key in BLOCKS:
        x[key] = np.column_stack([blocks[c] for c in key])
    if not all(np.isfinite(v).all() for v in x.values()):
        raise ValueError("nonfinite geometry")
    return x, fixed, pairs
