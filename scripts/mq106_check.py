"""Independent mask and score audit. Run with archived data and OpenCV.

python -B scripts/mq106_check.py RUN MQ90 MQ88 MQ105 NEW_JSON
"""
import argparse
from pathlib import Path

import numpy as np

from mq8_data import digest, dump
from mq77_inputs import load, seal
from mq77_policy import require
from mq90_auto import LABELS
from mq90_score import LOCKED
from mq106_inputs import REGISTRY, PAIR, DINO


def images(run, name, report):
    """Decode packed rows separately, including byte padding."""
    raw, folder = run/(name+"_raw"), run/name
    v = run/(name+"_blind")
    info = seal(v, report["seal"])
    meta = seal(raw, info["raw"])
    seal(folder, info["inputs"])
    require(meta["inputs"] == info["inputs"] and meta["stats"] == report["capture"], "capture")
    tables = [load(p/f) for p, f in ((folder, "prompts.json"), (folder, "join.json"),
                                    (raw, "records.json"), (v, "votes.json"))]
    with (raw/"masks.bin").open("rb") as data:
        for q, side, rec, answer in zip(*tables, strict=True):
            h, w = rec["grid"]
            pixels = data.read((h*w+7)//8)
            raw_bits = np.unpackbits(np.frombuffer(pixels, dtype="u1"))
            mask = raw_bits[:h*w].reshape((h, w))
            require(q["sha"] == rec["sha"] == answer["sha"] and side["i"] == answer["i"]
                    and side.get("j") == answer["j"] and int(mask.sum()) == rec["area"]
                    and not raw_bits[h*w:].any(), "mask identity")
            yield side, mask, answer
        require(not data.read(1), "length")


def closest(m, points, original):
    # Vector norms instead of the production squared-distance routine.
    if not m.any():
        return original
    y, x = np.nonzero(m)
    pixel = np.stack((x, y), axis=-1)+.5
    def d(side):
        return min(np.linalg.norm(pixel-pt, axis=1).min() for pt in side)
    a, b = map(d, points)
    return original if a == b else (-1 if a < b else 1)


def hico(run, old):
    report = load(run/"hico.json")
    seal(old/"locked", LOCKED)
    seal(old/"replay", DINO)
    rows = load(old/"locked/decisions.json")
    det = load(old/"replay/decisions.json")
    y = [r["y"] for r in load(old/"corrected/labels.json", LABELS)]
    actual = {}
    for side, m, a in images(run, "hico", report):
        i = side["i"]
        o = det[i]["S"]
        pts = [[xy] for xy in side["wrists"]]
        s = closest(m, pts, o)
        t = closest(m, side["tips"] or pts, o)
        actual[i] = dict(O=o, S=s, tip_S=t)
        require(rows[i]["sha"] == a["sha"] and all(a["votes"][k] == v for k, v in actual[i].items()),
                "wrist or finger readout")
    for panel in ("source", "transfer", "crossed", "all"):
        for model in ("q4", "q8"):
            for arm in ("O", "S", "tip_S"):
                n = sum((actual[i][arm] if i in actual else r[model]["L"]) == y[i]
                        for i, r in enumerate(rows) if panel in ("all", r["panel"]))
                require(n == report["panels"][panel][model]["hits"][arm], "holding recount")
    return dict(eligible=len(actual), photos=len(rows), tallies=24, sha=digest(run/"hico.json"))


def visor(run, old, paired):
    import cv2
    cv2.setNumThreads(1)
    report = load(run/"visor.json")
    rows = load(old/"data/rows.json", REGISTRY)
    pairs = load(paired/"contact/pairs.json", PAIR)
    auto = {}
    for side, m, a in images(run, "visor", report):
        near = cv2.distanceTransform(1-m, cv2.DIST_L2, 3) <= 3
        num, den = [], []
        for coords in side["hands"]:
            x, y, u, v = np.rint(np.asarray(coords)/4).astype(int)
            region = near[y:v+1, x:u+1]
            num.append(int(region.sum()))
            den.append(region.size)
        require(a["den"] == den, "hand dimensions")
        k = (side["i"], side["j"])
        if m.any():
            require([int(m.sum()), *num] == a["values"][-1], "distances")
            margin = num[1]/den[1]-num[0]/den[0]
            s = a["fallback"] if abs(margin) <= 1e-10 else int(np.sign(margin))
        else:
            s = a["votes"]["B"]
        require(s == a["votes"]["S"] and k not in auto, "contact vote")
        auto[k] = s
    exact = [g for g in pairs if all(tuple(q) in auto for q in g)]
    require(len(exact)*2 == len(auto), "complete pairs")
    hits = [[auto[i, j] == rows[i]["gold"][j] for i, j in group] for group in exact]
    total = report["complete"]
    require(sum(map(all, hits)) == total["pairs"]["hits"]["S"] and
            sum(map(sum, hits)) == total["queries"]["hits"]["S"], "contact recount")
    for key in ("queries", "pairs"):
        for arm in "RVS":
            gap = report["all"][key]["hits"][arm]-total[key]["hits"][arm]
            require(gap == report["all"][key]["hits"]["B"]-total[key]["hits"]["B"], "fallback")
    return dict(pairs=len(exact), frames=len(auto), missing=len(pairs)-len(exact),
                sha=digest(run/"visor.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs=5, type=Path)
    base, ground, reg, groups, output = parser.parse_args().paths
    result = dict(hico=hico(base, ground), visor=visor(base, reg, groups))
    dump(output, result)
    print(result)
