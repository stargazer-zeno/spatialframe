"""Finite action grammar and anonymous execution for mq72_predict.

The parser consumes question text only. A rule reads one column for two
screen-ordered candidates. Zero marks a missing, unsupported or tied decision.
"""
import re
import numpy as np

from mq72_observe import PARTS, FIELDS
from mq16_fit import require

SEED = 20261227
RULES = {"up": ("height", 1), "down": ("height", -1), "bent": ("bend", 1),
         "straight": ("bend", -1), "raised_heel": ("heel", 1), "face": ("head", 1),
         "waist": ("hip", 1), "knee": ("knee", 1)}
CUT = {"bend": 10., "heel": .15}
DEPTH = r"\b(front|behind|ahead|forward[s]?|backward[s]?|back)\b"
LIFT = r"\b(rais(?:e|es|ed|ing)|lift(?:s|ed|ing)?|suspended|in the air|off the ground)\b"


def parse(question):
    q = " ".join(question.lower().split())
    part = q.split()[1]
    require(part in PARTS, "part")
    has = lambda pattern: re.search(pattern, q) is not None
    if part == "hand":
        if has(r"\b(hold|holds|held|holding|carrying|grasping)\b"):
            return "object"
        if has(r"\b(touch(?:ing|es)?|next to|on|cover(?:ing|s)?|support(?:ing|s)?|near)\b"):
            if has(r"\bknees?\b"):
                return "knee"
            if has(r"\b(hips?|waist)\b"):
                return "waist"
            if has(r"\b(mouth|ears?|chin|forehead|face)\b"):
                return "face"
        if has(LIFT):
            return "up"
    else:
        if has(r"\bheels?\b") and has(r"\btoes?\b") and has(LIFT):
            return "raised_heel"
        if has(LIFT) or has(r"\b(on top|above the rock)\b"):
            return "up"
        if has(r"\b(in contact with|touching|on) (?:the )?(ice|ground)\b|\bat the bottom\b"):
            return "down"
        if has(r"\b(bent|bend|bending)\b"):
            return "bent"
        if has(r"\b(straight|straightened|upright)\b"):
            return "straight"
    if has(DEPTH):
        return "depth"
    if has(r"\bcross(ed|ing)?\b"):
        return "cross"
    return "other"


def execute(code, obs, strict=False):
    """Return the chosen anonymous side, never a body-side answer."""
    if code not in RULES:
        return 0
    tool, direction = RULES[code]
    a, b = obs[:, FIELDS.index(tool)]
    if not np.isfinite([a, b]).all():
        return 0
    gap = (b-a)*direction
    if abs(gap) <= 1e-12 or (strict and abs(gap) < CUT.get(tool, .035)):
        return 0
    return int(np.sign(gap))


def programs(bank):
    code = np.array([parse(q) for q in bank["text"]])
    obs = bank["tools"]
    def apply(codes, strict=False):
        return np.array([execute(c, a, strict) for c, a in zip(codes, obs, strict=True)])
    p = apply(code)
    live = p != 0
    wrong = np.array([{"up": "bent", "down": "straight"}.get(k, "up") for k in code])
    rng = np.random.default_rng(SEED)
    moved = code.copy()
    for part in PARTS:
        i = rng.permutation(np.flatnonzero(live & (bank["part"] == part)))
        moved[i] = code[np.roll(i, 1)]
    return dict(code=code, moved=moved, P=p, M=apply(code, True), W=apply(wrong)*live,
                H=apply(["up"]*len(p))*live, S=apply(moved)*live)


def answer(screen, order, base):
    require(not np.any((screen != 0) & (order == 0)), "no identity")
    return np.where(screen != 0, screen*order, base)


def normalized(text):
    return np.array([" ".join(q.lower().split()) for q in text])


def groups(bank, prog):
    names = normalized(bank["text"])
    common = (prog["P"] != 0) & (prog["W"] != 0)
    result = []
    for name in np.unique(names):
        take = names == name
        require(len(set(bank["fold"][take])) == len(set(bank["group"][take])) == 1,
                "question leakage")
        if take.sum() > 1:
            result.append(np.flatnonzero(take & common))
    return result


def possible(rows, prog):
    same = prog["P"][rows] == prog["W"][rows]
    return bool(same.any() and (~same).any())
