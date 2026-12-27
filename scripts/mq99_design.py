"""Frozen MQ99 request layout, signed decoding and guards for prepare/capture.

The two axes are the physical paint and which anatomical side option A
represents. Model inputs contain only the image, the question and two choices.
"""
import hashlib
import json
from pathlib import Path

import numpy as np

from mq8_data import digest
from mq77_policy import require, sign
from mq91_capture import design, code as source
from mq91_views import sample

PROTOCOL = Path(__file__).resolve().parents[1]/"reports/mq99_decode/protocol.md"
PLAN = "2db73fa36c1ac0f7cf60108c03e3dec02d1984737a334d834a0fa6ffd399d72e"
PREV = "99def0275e77b0c4c2a218df3b8f3e11b91a5ca00ebc59682979aa682f344946"
RAW = "0379138a4ebc82c2a216f6b54e350df794f41f009017246285d3e1252ed3836a"
ARMS = ("X", "M")
NAMES = ("Left", "Right")
PAINT = ("Red", "Blue")


def code(names):
    return {**source(), **{name: digest(Path(__file__).with_name(name+".py"))
                            for name in ("mq99_design", "mq99_prepare", *names)}}


def population(mq91):
    require(digest(PROTOCOL) == PLAN, "changed plan")
    rows = design(mq91/"inputs")
    full = [j for j, r in enumerate(rows) if r["xy"]]
    small = [j for j in sample(rows) if rows[j]["xy"]]
    require(len(full) == 435 and len(small) == 7 and
            {rows[j]["h"] for j in small} == {-1, 1} and
            {rows[j]["part"] for j in small} == {"hand", "foot", "leg"}, "panel")
    return rows, full, small


def specs(r):
    """Each adjacent pair maps A to the same anatomical side."""
    part, h, xy, q = (r[k] for k in ("part", "h", "xy", "question"))
    require(part in ("hand", "leg", "foot") and h in (-1, 1) and np.shape(xy) == (2, 2)
            and xy[0][0] < xy[1][0] and "\n" not in q, "pair")
    jobs = []
    for swap in range(2):
        red = int(h < 0) ^ swap
        prefix = (q+"\nRed marks the person's "+NAMES[red].lower()+" "+part+
                  ". Blue marks the person's "+NAMES[1-red].lower()+" "+part+
                  ".\nSelect the label for that "+part+". Answer with A or B only.\n")
        for a in range(2):
            for arm in ARMS:
                choices = PAINT if arm == "X" else NAMES
                index = red ^ a if arm == "X" else a
                text = prefix+"A. "+choices[index]+"\nB. "+choices[1-index]
                key = f"{arm}{swap}{a}"
                jobs.append((key, swap, (key, text, xy, swap)))
    return jobs


def fingerprint(jobs, images):
    pixels = [hashlib.sha256(im.tobytes()).hexdigest() for im in images]
    require(len(set(pixels)) == len(pixels) == 2, "paired renders")
    record = json.dumps([jobs, pixels], ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(record.encode()).hexdigest()


def decode(jobs, logits):
    """Arrays indexed by arm, paint swap, then anatomical side of option A."""
    keys = [f"{arm}{s}{a}" for s in range(2) for a in range(2) for arm in ARMS]
    require([k for k, _, _ in jobs] == keys, "job order")
    z = np.asarray(logits, dtype=np.float64)
    require(z.shape == (8, 2) and np.isfinite(z).all(), "AB logits")
    delta = (z[:, 1]-z[:, 0]).reshape(2, 2, 2).transpose(2, 0, 1)
    aligned = delta*np.array([1, -1])
    return dict(vote=sign(aligned.mean((1, 2))).tolist(), delta=delta.tolist(),
                margin=aligned.tolist())


def control(r, jobs, blue_minus_red):
    """Encode fixed MQ91 EQ evidence twice independently. No new model call."""
    ab = []
    for key, s, (_, text, _, _) in jobs:
        b = text.rsplit("B. ", 1)[1]
        if key[0] == "X":
            second_blue = b == "Blue"
        else:
            blue_side = ("Right" if (r["h"] > 0) != bool(s) else "Left")
            second_blue = b == blue_side
        d = float(blue_minus_red[s])
        ab.append([0., d if second_blue else -d])
    return decode(jobs, ab)
