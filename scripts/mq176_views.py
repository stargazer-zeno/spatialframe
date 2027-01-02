"""MQ176 image and score conventions shared by preparation, inference and replay.

The network sees the full rendered image and one original question with its
response instruction. Only the final conversion uses anatomical side order.
"""
from hashlib import sha256
import numpy as np
from mq33_inputs import image
from mq34_views import render
from mq31_chains import prompt
from mq77_policy import require, sign

ARMS = ("L", "R", "B")
WORDS = ("Yes", "yes", "No", "no")
REV = {"q4": "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
       "q8": "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"}
IDS = {"q4": [9175, 9405, 2665, 2083], "q8": [9454, 9693, 2753, 2152]}


def prompts(question, part):
    def check(color):
        return (question+f"\nIs the {part} marked by the {color} ring the answer "
                "to the question above? Respond with Yes or No.")
    # The legacy chain helper handles feet and legs. Match MQ34's separate hand prompt.
    original = (prompt(question, part) if part != "hand" else
                question+"\nIdentify the hand by the color of the ring on it. Respond with a single color word.")
    return dict(L=original, R=check("red"), B=check("blue"))


def inputs(row):
    require(set(row) == {"photo", "question", "part", "xy"} and
            set(row["photo"]) == {"name", "size", "sha"}, "roster fields")
    text = prompts(row["question"], row["part"])
    xy = row["xy"]
    require(np.shape(xy) == (2, 2) and np.isfinite(xy).all() and xy[0][0] < xy[1][0]
            and np.all(np.asarray(xy) >= 0) and
            np.all(np.asarray(xy) < row["photo"]["size"]), "pair")
    with image(row["photo"]) as im:
        views = [render(im, ("", text["L"], xy, j)) for j in range(2)]
    stamp = dict(rgb=[sha256(v.tobytes()).hexdigest() for v in views],
                 texts={k: sha256(s.encode()).hexdigest() for k, s in text.items()})
    require(len(set(stamp["rgb"])) == 2 and len(set(stamp["texts"].values())) == 3,
            "palette or prompt collision")
    return views, text, stamp


def scores(values):
    """Each 2x14 matrix is ordered by swap 0 then 1. Return screen margins."""
    y = np.asarray([values[k]["scores"] for k in ARMS], dtype=float)
    require(y.shape == (3, 2, 14) and np.isfinite(y).all(), "scores")
    blue = np.logaddexp(y[0, :, 8], y[0, :, 9])
    red = np.logaddexp(y[0, :, 6], y[0, :, 7])
    c = (blue-red)*[1, -1]
    yes = np.logaddexp(y[1:, :, 10], y[1:, :, 11])
    no = np.logaddexp(y[1:, :, 12], y[1:, :, 13])
    s = yes-no
    r, b = s[0, 1]-s[0, 0], s[1, 0]-s[1, 1]
    return c, s, np.array([c.mean(), r, b, (r+b)/2])


def convert(margins, order):
    require(margins.shape == (len(order), 4) and order.shape == (len(order),) and
            np.isin(order, [-1, 1]).all(), "candidate alignment")
    return sign(margins)*order[:, None]
