"""Image-only ground-plane tools for the S3c controlled rotation experiment.

Called by v4_s3c_run on RGB and explicit viewpoint questions. The program
assumes two colored balls or one basketball, an isolated central object and
a lateral standing observer against an achromatic background. No file or
trajectory information enters observation, tool selection or decisions.
"""
from dataclasses import dataclass
import math
import re

import cv2
import numpy as np


@dataclass(frozen=True)
class Request:
    viewer: str
    target: str
    relation: str
    anchor: str

    @property
    def frame(self):
        if self.viewer == 'camera':
            return 'camera'
        if self.viewer == self.anchor:
            return 'intrinsic'
        if self.viewer == 'woman':
            return 'addressee'
        raise ValueError('ambiguous observer')

    @property
    def tools(self):
        steps = ['color_pair'] if self.target.endswith('sphere') else ['ball_and_object']
        if self.frame == 'intrinsic':
            steps.append('orientation')
        if self.frame == 'addressee':
            steps.append('observer')
        return steps


def parse(question):
    m = re.fullmatch(r"from the (.+?)'s viewpoint, is the (.+?) "
                     r"(in front of|behind|to the left of|to the right of) the (.+?)\?",
                     ' '.join(question.lower().replace('’', "'").split()))
    if not m:
        raise ValueError('not an explicit viewpoint question')
    return Request(*m.groups())


def components(mask, side=1):
    binary = mask.astype('uint8')
    if side > 1:
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((side, side), 'uint8'))
    _, _, stats, _ = cv2.connectedComponentsWithStats(binary)
    return [tuple(map(int, row)) for row in stats[1:] if row[4] >= 8]


def center(box, fraction=.5):
    x, y, w, h = box[:4]
    return [x+(w-1)/2, y+(h-1)*fraction]


def sphere(mask):
    # Color segmentation can split the visible cap under occlusion.
    items = components(mask, 3)
    if not items:
        return None
    return list(max(items, key=lambda b: b[4])[:4])


def basketball(r, g, b):
    mask = (r-g > 15) & (g < .68*r) & (r > 30) & (r < 155) & (g-b < 25)
    extent = min(mask.shape)
    picks = []
    for x, y, w, h, area in components(mask, 2):
        fill = area / (w*h)
        aspect = min(w, h)/max(w, h)
        if .018*extent <= max(w, h) <= .085*extent and aspect >= .68 and fill >= .5:
            score = aspect - abs(fill-math.pi/4) + min(area/extent**2, .002)*50
            picks.append((score, [x, y, w, h]))
    return max(picks)[1] if picks else None


def foreground(rgb, ball):
    """Find the isolated central body and separate tall, peripheral person."""
    height, width = rgb.shape[:2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    signal = (gray < 94) | (gray > 186) | (np.ptp(rgb, axis=2) > 24)
    # Long outlines help include the hood of a pale car and the laptop base.
    signal |= cv2.Canny(gray, 42, 105) > 0
    if ball:
        x, y, w, h = ball
        signal[max(y-2, 0):y+h+3, max(x-2, 0):x+w+3] = False
    items = components(signal, max(3, round(width/56)))
    center_boxes, people = [], []
    for box in items:
        x, y = center(box)
        if box[4] < width*height*.0006:
            continue
        if abs(x/width-.5) > .29 and box[3] > box[2]*1.2:
            people.append(box)
        elif abs(x/width-.5) < .18 and abs(y/height-.5) < .22:
            center_boxes.append(box)
    person = max(people, key=lambda b: b[4]) if people else None
    anchor = max(center_boxes, key=lambda b: b[4]) if center_boxes else None
    return (list(anchor[:4]) if anchor else None, list(person[:4]) if person else None)


def observe(rgb, target, anchor):
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError('expected uint8 RGB')
    r, g, b = rgb.astype(np.int16).transpose(2, 0, 1)
    if target == 'basketball':
        ball = basketball(r, g, b)
        obj, person = foreground(rgb, ball)
    else:
        masks = {'red sphere': (r > g+35) & (r > b+35),
                 'blue sphere': (b > g+35) & (b > r+35),
                 'yellow sphere': (r > b+35) & (g > b+35),
                 'green sphere': (g > b+35) & (g > r+35)}
        ball, obj, person = sphere(masks[target]), sphere(masks[anchor]), None
    return dict(size=[rgb.shape[1], rgb.shape[0]], ball=ball, anchor=obj, person=person)


def crop_bounds(box):
    x, y = center(box)
    radius = round(max(box[2:4])*.68)
    return tuple(round(v) for v in (x-radius, y-radius, x+radius, y+radius))


def lateral_sign(azimuth, polar):
    a, p = math.radians(azimuth), math.radians(polar)
    x, z = -math.sin(a), -math.cos(a)*math.cos(p)
    length = math.hypot(x, z)
    if length < 1e-8:
        return None
    return x/length, z/length


def decide(request, obs, mode='continuous'):
    """Signed directional projection in (right, away from camera) coordinates.

    For a viewer, a target in front of an anchor is nearer to the viewer.
    For an intrinsic frame it lies along the anchor's own forward vector.
    """
    if mode not in ('continuous', 'side_only', 'camera_only', 'reverse', 'center_prior', 'image_centers'):
        raise ValueError(mode)
    if not obs['ball'] or not obs['anchor']:
        return None
    balls = request.target.endswith('sphere')
    cx, cy = center(obs['ball'], .5 if mode == 'image_centers' else 1.)
    ax, ay = center(obs['anchor'], .5 if mode == 'image_centers' else (1. if balls else .76))
    if mode == 'center_prior':
        ax, ay = [(v-1)/2 for v in obs['size']]
    dx, dz = cx-ax, 1.35*(ay-cy)
    frame = 'camera' if mode == 'camera_only' else request.frame
    if frame == 'camera':
        fx, fz = 0., 1.
    elif frame == 'addressee':
        if not obs['person']:
            return None
        # The observer faces the object across the scene.
        hx, hy = center(obs['person'], 1.)
        fx, fz = ax-hx, 1.35*(hy-ay)
    else:
        if obs.get('angles') is None:
            return None
        direction = lateral_sign(*obs['angles'])
        if direction is None:
            return None
        fx, fz = direction
    if mode == 'side_only' and frame != 'camera':
        fz = 0.
    if mode == 'reverse' and frame != 'camera':
        fx, fz = -fx, -fz
    scale = math.hypot(fx, fz)*math.hypot(dx, dz)
    if scale < 1e-8:
        return None
    front = (fx*dx + fz*dz) * (1 if frame == 'intrinsic' else -1)
    right = fz*dx - fx*dz
    margin = {'in front of': front, 'behind': -front, 'to the right of': right,
              'to the left of': -right}[request.relation] / scale
    # Directions within a small band around perpendicular are not affirmative.
    return dict(answer='Yes' if margin > .05 else 'No', margin=margin)
