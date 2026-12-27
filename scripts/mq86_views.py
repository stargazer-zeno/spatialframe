"""Build paired hand crops and full-person controls for MQ86.

Called by mq86_capture and mq86_decode on MQ84's sealed training views.
No annotated wrist identities, task answers or object boxes are used for layout.
"""
from hashlib import sha256
import math
from pathlib import Path

from mq8_vlm import tag
from mq33_inputs import image
from mq57_capture import SUFFIX
from mq57_prepare import photo
from mq77_policy import require

PLAN = "82996dad7f1e421c6cc33ea447435b80ff675b7a26cbf5ad7081dd83884555d5"
PROTOCOL = Path(__file__).resolve().parents[1]/"reports/mq86_tiles/protocol.md"
ARMS = ("C0", "C1", "G0", "G1", "D0", "D1", "O")
SIDE = 320
GRAY = (128, 128, 128)


def rotation(i):
    j = i % len(ARMS)
    return ARMS[j:] + ARMS[:j]


def square(x, y, width):
    return x-width/2, y-width/2, x+width/2, y+width/2


def area(a, b):
    return max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))


def boxes(size, person, points):
    w, h = size
    p, q = points
    x, y, u, v = person
    require(p[0] < q[0] and w > 0 and h > 0 and x < u and y < v, "order or frame")
    require(all(0 <= a < w and 0 <= b < h for a, b in points), "out of bounds")
    x, y = min(x, p[0]), min(y, *(r[1] for r in points))
    u, v = max(u, q[0]), max(v, *(r[1] for r in points))
    unit = max(u-x, v-y)
    side = .45*unit
    large = square((x+u)/2, (y+v)/2, 1.10*unit)
    small = [square(*r, side) for r in points]
    frame = (0, 0, w, h)
    # Areas describe the continuous source rectangles, including any padding.
    overlap = area(*small)
    inside = [area(t, frame) for t in small]
    both = (max(abs(p[0]-q[0]), abs(p[1]-q[1])) <= side/2)
    info = dict(overlap=overlap > 0, other_wrist=both,
                edge=min(inside) < side**2*(1-1e-10),
                padding=max(0., 1-sum(inside)/(2*side**2)),
                overlap_fraction=overlap/(side**2),
                context=(2*side**2-overlap)/(1.10*unit)**2,
                distance=math.dist(p, q)/side)
    return large, small, info


def resize(im, box, side):
    from PIL import Image
    return im.transform((side, side), Image.Transform.EXTENT, box, Image.Resampling.BICUBIC,
                        fillcolor=GRAY)


def tiles(im, pts, scope, text):
    """Keep joint crops pixel-identical across orders. Apply the color rings last."""
    from PIL import Image
    full, small, info = boxes(im.size, scope, pts)
    zoom = [resize(im, t, SIDE) for t in small]
    body = resize(im, full, SIDE)
    scale = SIDE/(full[2]-full[0])
    coords = [(scale*(x-full[0]), scale*(y-full[1])) for x, y in pts]
    width = 2*SIDE
    w, h = im.size
    factor = min(width/w, SIDE/h)
    tx, ty = (width-factor*w)/2, (SIDE-factor*h)/2
    native = im.transform((width, SIDE), Image.Transform.AFFINE,
                          (1/factor, 0, -tx/factor, 0, 1/factor, -ty/factor),
                          Image.Resampling.BICUBIC, fillcolor=GRAY)
    mapped = [(factor*x+tx, factor*y+ty) for x, y in pts]
    out = {}
    for arm in ARMS:
        canvas = native
        marks = mapped
        if arm != "O":
            swap = int(arm[1])
            indices = (swap, swap) if arm[0] == "D" else (swap, 1-swap)
            canvas = Image.new("RGB", (width, SIDE), GRAY)
            marks = []
            for j, i in enumerate(indices):
                a, b = coords[i] if arm[0] == "G" else (SIDE/2, SIDE/2)
                canvas.paste(body if arm[0] == "G" else zoom[i], (j*SIDE, 0))
                marks.append((a+j*SIDE, b))
        out[arm] = [(tag(canvas, marks, flip), text) for flip in (0, 1)]
    return out, info


def render(row):
    record = row["im"]
    if row["panel"] == "mirror":
        im = image(record)
        spec, reverse = row["specs"]
        require(spec[1:3] == reverse[1:3] and [spec[-1], reverse[-1]] == [0, 1], "spec")
        pts, text = spec[2], spec[1]
        scope = (0, 0, *im.size)
    else:
        require(row["panel"] in ("source", "transfer"), "panel")
        im = photo(record)
        pts = record["points"]
        text = "Which marked hand is holding the " + record["name"].replace("_", " ") + "?" + SUFFIX
        scope = record["person"]
    require(text.endswith(SUFFIX), "color prompt")
    jobs, geometry = tiles(im, pts, scope, text)
    stamp = dict(prompt=sha256(text.encode()).hexdigest(),
                 rgb={a: [sha256(v.tobytes()).hexdigest() for v, _ in jobs[a]] for a in ARMS})
    require(all(v[0] != v[1] for v in stamp["rgb"].values()), "no change in color")
    return jobs, stamp, geometry
