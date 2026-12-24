"""Generate independent perspective car scenes with two crossed observer roles.

Usage: python scripts/v5_generate.py --out NEW_DIR --train 1200 --dev 200 --seed 20261224
Public inputs are the PNGs and public/*.jsonl. The two root manifests contain
supervision for the trainer. Keep them and sealed/ out of inference prompts.
"""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import combinations
import json
import math
from pathlib import Path
import random

import numpy as np
from PIL import Image, ImageDraw

SIZE, SCALE = 320, 2
COLORS = {"red": (225, 45, 48), "blue": (29, 112, 225), "yellow": (252, 197, 27),
          "green": (19, 161, 92)}
# Reserve the entire unordered palette: A/B swaps alone leave the same queries.
PALETTES = {"train": [("green", "red", "yellow"), ("green", "blue", "yellow"),
                      ("green", "red", "blue")],
            "dev": [("red", "blue", "yellow")]}
PAIRS = list(combinations(range(4), 2))
MIN_GAP = .18


def direction(theta):
    return math.sin(theta), math.cos(theta)


def unit(x, z):
    n = math.hypot(x, z)
    return x / n, z / n


def labels(d, f):
    """Position first, heading second: AA, AB, BA, BB."""
    front, right = [], []
    for x, z in d:
        for u, v in f:
            front.append(x*u + z*v)
            right.append(x*v - z*u)
    return [[int(v > 0) for v in axis] for axis in (front, right)], min(
        abs(v) for v in front + right)


def signature(y):
    return [v for axis in y for v in axis] + [
        int(axis[i] != axis[j]) for axis in y for i, j in PAIRS]


def project(cam, x, z, h=0.):
    """Pinhole at (0, distance*sin(pitch), -distance*cos(pitch))."""
    s, c, distance, focal, ox, oy = cam
    k = focal / (distance + c*z - s*h)
    return ox + k*x, oy - k*(s*z + c*h)


def ground(cam, point):
    s, c, distance, focal, ox, oy = cam
    a, b = (point[0]-ox)/focal, (oy-point[1])/focal
    z = b*distance / (s - b*c)
    return a*(distance + c*z), z


def world(car, u, v):
    x, z, fx, fz = car
    return x + u*fz + v*fx, z - u*fx + v*fz


def bounds(cam, car):
    pts = [project(cam, *world(car, u, v), h)
           for u in (-.52, .52) for v in (-.93, .93) for h in (0., .78)]
    x, z = zip(*pts)
    return min(x), min(z), max(x), max(z)


def disjoint(boxes):
    return all(a[2]+3 < b[0] or b[2]+3 < a[0] or a[3]+3 < b[1] or b[3]+3 < a[1]
               for a, b in combinations(boxes, 2))


def candidate(rng):
    for _ in range(4000):
        phi = rng.random()*math.tau
        d = [direction(phi), direction(phi + rng.choice([-1, 1])*rng.uniform(.58, math.pi-.58))]
        f = [direction(rng.random()*math.tau) for _ in range(3)]
        y, gap = labels(d, f[:2])
        if gap < MIN_GAP:
            continue
        points = [(0., 0.)]
        for x, z in d:
            length = rng.uniform(3.2, 5.1)
            points.insert(-1, (-x*length, -z*length))
        cx, cz = [(min(a)+max(a))/2 for a in zip(*points)]
        cars = [(x-cx, z-cz, *v) for (x, z), v in zip(points, f)]
        pitch = math.radians(rng.uniform(42., 61.))
        base = (math.sin(pitch), math.cos(pitch), rng.uniform(11., 15.))
        unit_boxes = [bounds((*base, 1., 0., 0.), c) for c in cars]
        left, top = min(b[0] for b in unit_boxes), min(b[1] for b in unit_boxes)
        right, bottom = max(b[2] for b in unit_boxes), max(b[3] for b in unit_boxes)
        focal = min(43*base[2], rng.uniform(.79, .87)*SIZE/max(right-left, bottom-top))
        ox = rng.uniform(15-focal*left, SIZE-15-focal*right)
        oy = rng.uniform(15-focal*top, SIZE-15-focal*bottom)
        cam = (*base, focal, ox, oy)
        boxes = [bounds(cam, car) for car in cars]
        if disjoint(boxes):
            return dict(camera=cam, cars=cars, boxes=boxes, gap=gap, d=d, f=f[:2], y=y)
    raise RuntimeError('scene geometry sampling failed')


def audit(scene):
    """Recover poses from camera rays and check octants via relative bearings."""
    cam, cars = scene['camera'], scene['cars']
    boxes = [bounds(cam, car) for car in cars]
    if not disjoint(boxes) or any(min(b[:2]) < 10 or max(b[2:]) > SIZE-10 for b in boxes):
        raise ValueError('visibility failure')
    def anchor(car, forward):
        return ground(cam, project(cam, *world(car, 0., forward)))
    center = [anchor(car, 0.) for car in cars]
    tip = [anchor(car, .7) for car in cars[:2]]
    d = [unit(center[2][0]-x, center[2][1]-z) for x, z in center[:2]]
    f = [unit(x-p, z-q) for (x, z), (p, q) in zip(tip, center)]
    if not np.allclose([d, f], [scene['d'], scene['f']], rtol=0, atol=1e-10):
        raise ValueError('vector mismatch')
    turns = [(math.atan2(*a)-math.atan2(*b)) % math.tau for a in d for b in f]
    if min(abs(math.remainder(t, math.pi/2)) for t in turns) < math.asin(MIN_GAP)-1e-10:
        raise ValueError('near boundary')
    expected = [[int(t < math.pi/2 or t > 3*math.pi/2) for t in turns],
                [int(t < math.pi) for t in turns]]
    if scene['y'] != expected:
        raise ValueError('crossed answer mismatch')


def shade(rgb, factor):
    return tuple(min(255, round(c*factor)) for c in rgb)


def draw_car(draw, cam, car, color):
    def at(u, v, h):
        return tuple(round(q*SCALE) for q in project(cam, *world(car, u, v), h))
    def face(points, fill, outline=None):
        draw.polygon([at(*p) for p in points], fill=fill, outline=outline)
    def plane(u, v, w, l, h, fill):
        face([(u-w, v-l, h), (u+w, v-l, h), (u+w, v+l, h), (u-w, v+l, h)], fill)
    def ring(w, rear, nose, h):
        return [(-w, rear, h), (w, rear, h), (w, nose, h), (-w, nose, h)]
    def panel(low, high, paints):
        for i in range(4):
            j = (i+1) % 4
            if facing[i] > 0:
                face([low[i], low[j], high[j], high[i]], paints[i])
    x, z, fx, fz = car
    zcam = -cam[1]*cam[2]
    side, nose = -x*fz - (zcam-z)*fx, -x*fx + (zcam-z)*fz
    facing = [-nose+.87, side+.45, nose+.87, -side+.45]
    dark = (28, 36, 47)
    for sign in (-1, 1):
        for v in (-.56, .56):
            plane(sign*.41, v, .09, .18, .13, dark)
    bottom, deck = ring(.43, -.85, .85, .14), ring(.45, -.87, .87, .42)
    panel(bottom, deck, [shade(color, k) for k in (.57, .65, .77, .80)])
    face(deck, color, shade(color, .72))
    for sign in (-1, 1):
        if side*sign > .44:
            for v in (-.56, .56):
                for r, paint in ((.195, dark), (.11, (171, 189, 198)), (.042, dark)):
                    face([(sign*.48, v+r*math.sin(t*math.pi/8), .2+r*math.cos(t*math.pi/8))
                          for t in range(16)], paint)
        plane(sign*.29, .78, .106, .052, .436, (255, 255, 227))
        plane(sign*.31, -.78, .086, .052, .436, (110, 19, 33))
    plane(0, .83, .145, .025, .44, dark)
    plane(0, -.79, .14, .05, .44, dark)
    glass = ring(.37, -.63, .47, .43)
    roof = ring(.32, -.43, .22, .75)
    for i in range(4):
        j = (i+1) % 4
        corners = [glass[i], glass[j], roof[j], roof[i]]
        pts = [at(*p) for p in corners]
        if sum(a[0]*b[1]-b[0]*a[1] for a,b in zip(pts, pts[1:]+pts[:1])) < 0:
            face(corners, [(44, 60, 77), (41, 61, 86), (116, 176, 199), (65, 97, 119)][i], dark)
    face(roof, shade(color, 1.12), shade(color, .67))
    face([(u,v,.764) for u,v in [(-.075,-.34),(.075,-.34),(.075,-.1),(.21,-.1),
          (0,.145),(-.21,-.1),(-.075,-.1)]], (251, 254, 255), dark)


def render(scene, roles, rng):
    cam, cars = scene['camera'], scene['cars']
    base = rng.choice([(184, 197, 194), (188, 186, 175), (185, 191, 203), (179, 189, 176)])
    im = Image.new('RGB', (SIZE*SCALE,)*2, base)
    draw = ImageDraw.Draw(im)
    offset = rng.random()
    # Project the complete grid across the camera frustum. Use the vanishing
    # point for the far end of the longitudinal lines.
    sn, cs, _, focal, ox, oy = cam
    horizon = (ox*SCALE, (oy-focal*sn/cs)*SCALE)
    for k in range(-12, 13):
        q = (k + offset)*1.45
        p = project(cam, q, -9.)
        draw.line([(p[0]*SCALE, p[1]*SCALE), horizon], shade(base, .91), width=2)
    for k in range(-6, 28):
        q = (k + offset)*1.45
        y = project(cam, 0, q)[1]*SCALE
        draw.line([(0,y), (SIZE*SCALE,y)], shade(base, .91), width=2)
    for car in cars:
        for scale, level in [(1.18,.82), (1.04,.64)]:
            footprint = []
            for t in range(24):
                x,z = world(car, scale*.55*math.sin(t*math.pi/12), scale*math.cos(t*math.pi/12))
                footprint.append(tuple(v*SCALE for v in project(cam, x+.10, z-.09)))
            draw.polygon(footprint, shade(base,level))
    for car, role in zip(cars, roles):
        draw_car(draw, cam, car, COLORS[role])
    return im.resize((SIZE, SIZE), Image.Resampling.LANCZOS)


def line(stream, row):
    print(json.dumps(row, sort_keys=True, separators=(',', ':'), allow_nan=False), file=stream)


def role_order(name, n, rng):
    """Assign each visible color to every role, balancing incomplete blocks."""
    palettes = PALETTES[name].copy()
    rng.shuffle(palettes)
    offset = rng.randrange(3)
    swap = rng.randrange(2)
    roles = []
    for i in range(n):
        block, index = divmod(i, len(palettes))
        trio = palettes[index]
        k = (block + index + offset) % 3
        a, b, target = trio[k:] + trio[:k]
        if (block//3 + swap) % 2:
            a, b = b, a
        roles.append((a, b, target))
    rng.shuffle(roles)
    return roles


def split(root, name, n, seed, hashes):
    rng = random.Random(f'v5:{seed}:{name}')
    roles = role_order(name, n, rng)
    total = [0]*20
    stats = Counter()
    scenes = []
    for role in roles:
        # Balance individual answers and all six transitions per axis, without
        # selecting on model outputs or reusing a scene across splits.
        pool = [candidate(rng) for _ in range(6)]
        scene = min(pool, key=lambda r: sum(t*(2*x-1) for t,x in zip(total, signature(r['y']))))
        audit(scene)
        total = [t+2*x-1 for t,x in zip(total, signature(scene['y']))]
        stats[','.join(role)] += 1
        scenes.append((scene, role))
    rng.shuffle(scenes)
    with (root/f'{name}.jsonl').open('x') as private, (root/'public'/f'{name}.jsonl').open('x') as public, \
            (root/'sealed'/f'{name}.jsonl').open('x') as audit_file:
        for scene, role in scenes:
            uid = sha256(repr(scene['cars']).encode()).hexdigest()[:24]
            image = 'images/'+uid+'.png'
            with (root/image).open('xb') as png:
                render(scene, role, rng).save(png, format='PNG', compress_level=2)
            checksum = sha256((root/image).read_bytes()).hexdigest()
            if checksum in hashes:
                raise ValueError('repeated image')
            hashes.add(checksum)
            row = dict(id=uid, image=image, group=uid, roles=role)
            line(public, row)
            line(private, dict(**row, **{k:scene[k] for k in ('d','f','y')}))
            line(audit_file, dict(id=uid, sha256=checksum, **scene))
    ones = [(n+t)//2 for t in total]
    return dict(scenes=n, questions=8*n, roles=dict(stats), pair_order=PAIRS,
                front_ones=ones[:4], right_ones=ones[4:8],
                front_changes=ones[8:14], right_changes=ones[14:])


def generate(out, train, dev, seed):
    if min(train, dev) < 0 or train+dev == 0:
        raise ValueError('need at least one scene and nonnegative counts')
    out.mkdir(parents=True, exist_ok=False, mode=0o700)
    for folder in ('images','public','sealed'):
        (out/folder).mkdir()
    seen = set()
    summary = {s:split(out,s,n,seed,seen) for s,n in [('train',train),('dev',dev)]}
    summary.update(seed=seed, min_gap=MIN_GAP, size=SIZE, independent_human_review=False,
                   generator_sha256=sha256(Path(__file__).read_bytes()).hexdigest())
    (out/'manifest.json').write_text(json.dumps(summary, indent=2, sort_keys=True)+'\n')
    print(json.dumps(summary, sort_keys=True), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--train', type=int, default=1200)
    parser.add_argument('--dev', type=int, default=200)
    parser.add_argument('--seed', type=int, default=20261224)
    args = parser.parse_args()
    generate(args.out, args.train, args.dev, args.seed)
