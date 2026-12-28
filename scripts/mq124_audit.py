"""Independent MQ124 geometry and change audit using raw pose coordinates.

python -B scripts/mq124_audit.py MQ16 MQ8 MQ33 MQ122 RUN RESULT_PIN NEW_JSON
Verify legacy covered votes and new motions with scalar arithmetic. No raw
landmarks, per-question answers or identifiers are emitted.
"""
import argparse
from collections import Counter
from pathlib import Path
import math

import numpy as np
from mq8_data import checked, dump, read
from mq23_transfer import verify, PREDICTIONS
from mq30_data import plan
from mq61_score import array
from mq72_agent import parse
from mq77_inputs import load, seal
from mq77_policy import require
from mq101_audit import answers
from mq105_prepare import SOURCES
from mq123_frozen import S
from mq124_inputs import ARMS


def scalar(pts, size, part, code):
    """Use separate landmark indexing and interior angles to recount rule votes."""
    w, h = size
    def get(i):
        x, y, c = pts[i]
        return (x, y) if c >= .5 and 0 <= x < w and 0 <= y < h else None

    def mean(keys):
        points = [get(i) for i in keys if get(i) is not None]
        if points:
            return tuple(sum(v)/len(v) for v in zip(*points))

    def hand(j):
        valid = [i for i in range(91+21*j, 112+21*j) if get(i)]
        return mean(valid) if len(valid) >= 5 else get(9+j)

    def value(k, j):
        hip, knee, ankle = [get(n+j) for n in (11, 13, 15)]
        heel, toes = get(19+3*j), mean((17+3*j, 18+3*j))
        if k in ("up", "down"):
            if part == "hand":
                y = hand(j)[1] if hand(j) else None
            elif part == "foot":
                y = (heel[1]+toes[1])/2 if heel and toes else None
            else:
                y = ankle[1] if ankle else None
            return None if y is None else (y if k == "down" else -y)/h
        if k in ("bent", "straight"):
            start, joint, end = ([get(n+j) for n in (5, 7, 9)] if part == 'hand'
                                 else (hip, knee, ankle))
            if not start or not joint or not end or start == joint or end == joint:
                return None
            a, b, c = math.dist(start, joint), math.dist(joint, end), math.dist(start, end)
            deg = math.degrees(math.acos(max(-1., min(1., (a*a+b*b-c*c)/(2*a*b)))))
            return deg if k == "straight" else -deg
        if k == "raised_heel":
            if heel and toes and heel != toes:
                return (toes[1]-heel[1])/math.dist(heel, toes)
            return None
        refs = {"face": (0,), "waist": (11, 12), "knee": (13, 14)}
        if k in refs and hand(j) and all(get(i) for i in refs[k]):
            return -min(math.dist(hand(j), get(i)) for i in refs[k])/h

    def pick(k, strict):
        a, b = value(k, 0), value(k, 1)
        if a is None or b is None:
            return 0
        minimum = {"bent": 10, "straight": 10, "raised_heel": .15}.get(k, .035)
        if abs(a-b) <= 1e-12 or (strict and abs(a-b) < minimum):
            return 0
        return 1 if b > a else -1

    primary = pick(code, True)
    if not primary:
        return (0, 0, 0)
    wrong = {"up": "bent", "down": "straight"}.get(code, "up")
    return primary, pick("up", False), pick(wrong, False)


def main(source, hand, lower, base, run, pin, out):
    result = load(run/"results.json", pin)
    meta = seal(run/"blind", result["blind"])
    seal(run/"selected", meta["selected"])
    seal(base/"blind", S)
    before = array(base/"blind/decisions.npz")
    data = array(run/"selected/measures.npz")
    after = array(run/"blind/votes.npz")
    public, idx, _, part = plan(source)
    verify(hand, {"pose.seal.json": PREDICTIONS["pose.seal.json"]})
    hands = {r["id"]: r for r in checked(hand, "teacher.jsonl", "pose.seal.json")}
    seal(lower/"data", SOURCES["lower"])
    legs = {r["sha"]: r for r in read(lower/"data/raw.jsonl")}
    votes, patterns = [], Counter()
    for n, i in enumerate(before["ids"]):
        require(i == after["ids"][n] == data["ids"][n], "alignment")
        if part[i] == "hand":
            r = hands[idx[i]["id"]]
            pts, size = r["joints"], r["size"]
        else:
            r = legs[public[i]["sha"]]
            pts, size = r["joints"][0], r["boxes"][0][2:]
        votes.append(scalar(pts, size, part[i], parse(public[i]["question"])))
        if data["h"][n] == 0 and votes[-1][0] and part[i] == "leg":
            def valid(j):
                x, y, s = pts[j]
                return s >= .5 and 0 <= x < size[0] and 0 <= y < size[1]
            patterns[tuple(sum(map(valid, (j, j+1))) for j in (11, 13, 15))] += 1
    predictions = {}
    for j, k in enumerate(ARMS):
        values = np.array(votes)[:, j]
        np.testing.assert_array_equal(values, data[k])
        use = (data["h"] == 0) & (values != 0)
        predictions[k] = np.where(use[:, None], values[:, None], before["values"])
        np.testing.assert_array_equal(predictions[k], after[k])
        np.testing.assert_array_equal(after[k+"_cost"], before["costs"]*(~use)[:, None])
    require(result["scored"] == bool(np.any(predictions["M"] != before["values"])), "scoring gate")
    checks = 0
    if result["scored"]:
        y, _ = answers(source, before["ids"])
        hits = before["values"] == y[:, None]
        for k, pred in predictions.items():
            ok = pred == y[:, None]
            p = result["panels"]["all"]
            require(ok.sum(0).tolist() == p["scores"][k]["correct"] and
                    sum(~ok.any(1)) == p["scores"][k]["failed"], "totals")
            for j, c in enumerate(p["changes"][k]["models"]):
                require(c["gain"] == sum(ok[:, j] & ~hits[:, j]) and
                        c["harm"] == sum(hits[:, j] & ~ok[:, j]), "gains")
                checks += 1
    dump(out, dict(results=pin, scalar_votes=len(votes)*3, outputs=sum(v.size for v in predictions.values()),
                   paired=checks, leg_support=[dict(hips=k[0], knees=k[1], ankles=k[2], n=v)
                                              for k, v in patterns.items()]))
    print(load(out))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("source", "hand", "lower", "base", "run", "pin", "out"):
        p.add_argument(k, type=str if k == "pin" else Path)
    main(**vars(p.parse_args()))
