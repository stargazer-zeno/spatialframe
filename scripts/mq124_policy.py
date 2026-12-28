"""MQ124 bilateral measurements in anatomical order. Called by mq124_inputs.

The only inputs are a question, frame dimensions and one whole-body pose.
No left-to-right screen ordering or circle separation is needed for a vote.
"""
import numpy as np
from mq8_data import candidate
from mq31_chains import extract
from mq72_agent import execute, parse, RULES
from mq72_observe import angle, FIELDS, PARTS
from mq77_policy import require


def measurements(pts, size, part):
    w, h = size
    require(w > 0 and h > 0 and part in PARTS and np.shape(pts) == (133, 3)
            and np.isfinite(pts).all(), "input")
    def point(i):
        x, y, s = pts[i]
        return (x, y) if s >= .5 and 0 <= x < w and 0 <= y < h else None
    body = extract(pts, size, "coco133")
    obs = np.full((2, len(FIELDS)), np.nan)
    ready = []
    for j in (0, 1):
        ankle, heel, toe = [body[k][j] for k in ("ankle", "heel", "toe")]
        a, b, c = [point(i+j) for i in ((5, 7, 9) if part == "hand" else (11, 13, 15))]
        if part == "hand":
            target = candidate(pts, j, w, h)
            ready.append(target is not None)
        else:
            foot = .5*(np.asarray(heel)+toe) if heel and toe else None
            target = foot if part == "foot" else ankle
            ready.append(foot is not None if part == "foot" else b is not None and ankle is not None)
            if foot is not None:
                length = np.linalg.norm(np.subtract(toe, heel))
                if length:
                    obs[j, FIELDS.index("heel")] = (toe[1]-heel[1])/length
        if target is not None:
            obs[j, FIELDS.index("height")] = -target[1]/h
            if part == "hand":
                for k, refs in (("head", (point(0),)), ("hip", body["hip"]), ("knee", body["knee"])):
                    if all(t is not None for t in refs):
                        obs[j, FIELDS.index(k)] = -min(np.linalg.norm(np.subtract(target, t))
                                                       for t in refs)/h
        bend = angle(a, b, c)
        if bend is not None:
            obs[j, FIELDS.index("bend")] = bend
        if b is not None:
            obs[j, FIELDS.index("middle")] = -b[1]/h
    return obs, sum(ready)


def decide(code, obs):
    """Withhold both controls outside the primary support. Zero means defer."""
    if code not in RULES:
        return "no_rule", (0, 0, 0)
    field = FIELDS.index(RULES[code][0])
    if not np.isfinite(obs[:, field]).all():
        return "missing", (0, 0, 0)
    value = execute(code, obs, strict=True)
    if not value:
        return "below_cut", (0, 0, 0)
    wrong = {"up": "bent", "down": "straight"}.get(code, "up")
    return "accepted", (value, execute("up", obs), execute(wrong, obs))


def observe(question, pts, size):
    part = question.lower().split()[1]
    code = parse(question)
    obs, complete = measurements(pts, size, part)
    reason, votes = decide(code, obs)
    return code, obs, complete, reason, votes
