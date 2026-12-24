"""Predict V5 from public role names and final RGB alone, without training.

Usage: python scripts/v5_pixels.py --data DIR --split dev --out NEW/pixels.jsonl
Optionally restrict to the first N rows with --limit N. Outputs nullable answers
for color boxes plus lamp direction and a fixed-heading control (*_camera.jsonl).
No renderer imports, poses, calibration, labels or paired answers are used.
"""
import argparse
from itertools import islice
import json
from pathlib import Path

import numpy as np
from PIL import Image


def masks(rgb):
    """Fixed paint and marker thresholds for the synthetic RGB domain."""
    r, g, b = np.moveaxis(np.asarray(rgb, dtype=np.int16), -1, 0)
    colors = {
        'red': (r > 150) & (r-g > 85) & (r-b > 80) & (g < 95),
        'blue': (b > 135) & (b-g > 60) & (b-r > 95),
        'yellow': (r > 147) & (g > 115) & (b < 85) & (g-b > 78),
        'green': (g > 109) & (g-r > 70) & (g-b > 46),
    }
    # Cream headlights, distinct from the neutral white roof arrow.
    front = (r > 238) & (g > 237) & (b > 198) & (b < 245) & (g-b > 11)
    rear = (r > 99) & (r < 122) & (g < 28) & (b > 26) & (b < 42) & (b-g >= 7)
    return colors, front, rear


def plane(points, width, height):
    """Approximate deprojection with one fixed viewpoint prior for every RGB."""
    uv = points - np.array([width, height]) / 2
    # The vertical image axis points down. Foreshortening is approximated
    # by 0.8, the horizon by 1.3 image widths above the principal point.
    return uv * np.array([1., -1.25]) / (1 + uv[..., 1:2] / (1.3 * width))


def lamp_midpoint(mask, lo, hi, center, span, w, h):
    ys, xs = np.nonzero(mask[lo[1]:hi[1]+1, lo[0]:hi[0]+1])
    if len(xs) < 2:
        return None
    pts = plane(np.column_stack((xs, ys)) + .5 + lo, w, h)
    # Discard glare near the center. Both lamps of an axle should remain
    # separated in the plane. Give each side equal weight despite aliasing.
    pts = pts[np.linalg.norm(pts-center, axis=1) > .2*span]
    if len(pts) < 2:
        return None
    residual = pts - pts.mean(axis=0)
    _, axes = np.linalg.eigh(residual.T @ residual)
    half = residual @ axes[:, -1] > 0
    if not half.any() or half.all():
        return None
    a, b = pts[half].mean(axis=0), pts[~half].mean(axis=0)
    if not .14*span < np.linalg.norm(a-b) < .52*span:
        return None
    return (a+b)/2


def observe(mask, lamps, tail):
    ys, xs = np.nonzero(mask)
    if len(xs) < 20:
        return None, None
    h, w = mask.shape
    lo, hi = np.array([xs.min(),ys.min()]), np.array([xs.max(),ys.max()])
    box = plane(np.stack([lo,hi])+.5, w, h)
    center = box.mean(axis=0)
    span = float(np.linalg.norm(box[1]-box[0]))
    if span < 8:
        return None, None
    head = lamp_midpoint(lamps, lo, hi, center, span, w, h)
    rear = lamp_midpoint(tail, lo, hi, center, span, w, h)
    if head is None and rear is None:
        return center, None
    if head is not None and rear is not None and (head-center) @ (rear-center) >= 0:
        return center, None
    forward = (center if head is None else head) - (center if rear is None else rear)
    length = float(np.linalg.norm(forward))
    if length < .15*span:
        return center, None
    return center, forward/length


def answer(points, headings):
    """Rows are front/right, columns AA, AB, BA, BB. Missing support stays null."""
    front, right = [], []
    for pos in points[:2]:
        for f in headings[:2]:
            if pos is None or points[2] is None or f is None:
                front.append(None)
                right.append(None)
                continue
            x, z = points[2] - pos
            for output, value in ((front, x*f[0]+z*f[1]), (right, x*f[1]-z*f[0])):
                output.append(int(value > 0) if abs(value) > 1e-8 else None)
    return [front, right]


def predict(rgb, roles):
    colors, head, rear = masks(rgb)
    if len(roles) != 3 or len(set(roles)) != 3 or not set(roles) <= colors.keys():
        raise ValueError('expected three different paint colors')
    observations = [observe(colors[k], head, rear) for k in roles]
    centers, headings = zip(*observations)
    return answer(centers, headings), answer(centers, [(0., 1.)]*2)


def infer(data, split, out, limit=None):
    if split not in ('train', 'dev') or (limit is not None and limit < 1):
        raise ValueError('invalid split or limit')
    control = out.with_name(out.stem + '_camera.jsonl')
    if out.exists() or control.exists():
        raise FileExistsError('choose new prediction paths')
    out.parent.mkdir(parents=True, exist_ok=True)
    seen = set()
    answered = [0, 0]
    failed_images = 0
    with (data/'public'/f'{split}.jsonl').open() as source, out.open('x') as primary, control.open('x') as fixed:
        for line in islice(source, limit):
            row = json.loads(line)
            if set(row) != {'id', 'image', 'group', 'roles'} or row['id'] in seen:
                raise ValueError('unexpected public schema or duplicate id')
            seen.add(row['id'])
            rel = Path(row['image'])
            if rel.parent != Path('images') or rel.suffix != '.png':
                raise ValueError('expected a relative public PNG')
            try:
                with Image.open(data/rel) as im:
                    outputs = predict(np.asarray(im.convert('RGB')), row['roles'])
            except OSError:
                failed_images += 1
                outputs = ([[None]*4, [None]*4],)*2
            for i, (pred, file) in enumerate(zip(outputs, (primary, fixed))):
                print(json.dumps(dict(id=row['id'], pred=pred), separators=(',', ':')), file=file)
                answered[i] += sum(v is not None for axis in pred for v in axis)
    print(json.dumps(dict(scenes=len(seen), questions=8*len(seen), unreadable=failed_images,
                          lamps_answered=answered[0], camera_answered=answered[1])))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--split', choices=('train', 'dev'), required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    infer(args.data, args.split, args.out, args.limit)
