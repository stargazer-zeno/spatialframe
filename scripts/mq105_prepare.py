"""Assemble MQ105 training-only inputs and route before any new observations.

python -B scripts/mq105_prepare.py MQ33 MQ39 MQ49 MQ91 MQ101 NEW
Outputs a sealed private snapshot. Scores and reference annotations are excluded.
"""
from collections import Counter
import argparse
import math
from pathlib import Path

import numpy as np

from mq8_data import digest, dump, read
from mq61_score import array
from mq77_inputs import load, seal
from mq77_policy import require, sign
from mq101_audit import PINS, same

PROTOCOL = Path(__file__).resolve().parents[1] / "reports/mq105_probe/protocol.md"
SOURCES = dict(lower="1ee941ebe7e70bdf69ec03261df15649704b84ecbad9d3b21137d282b648ce10",
               hands="a2a18dae3500a380b4ce86b6271d2be76709e31fb61cb5a771af6247738471ea",
               qwen="2b6bdd7d23a1801d407304fb0311260fae5ddd8f991d75dd7590a002cc875146",
               body="dd1d05f55e830cb1d63c769c3e83df83957c1716a7292cff896315aef64e5cfa",
               index=PINS["index"], decode=PINS["decode"])
SEED = 17


def versions():
    return dict(protocol=digest(PROTOCOL), code=digest(Path(__file__)), sources=SOURCES)


def matched(old, new, size):
    """Screen-order match only. It cannot verify subject identity."""
    return (len(old) == len(new) == 2 and
            all(math.dist(p, new[j]) <= .05 * math.hypot(*size)
                and math.dist(p, new[j]) < math.dist(p, new[1-j]) for j, p in enumerate(old)))


def choices(hand, diag, anon):
    if hand:
        t = diag["choices"]["track"]
        use = t["preserved"] or t["recovery"]
        return diag["original"], anon["track"] if use else [], t["left_index"] if use else None
    frame = diag["marks"]["frame"]["middle"]
    z = diag["marks"]["question"]["middle"]
    return frame["reason"], anon["question"]["middle"], z.get("left_index")


def requests(rows):
    """Compare policies under identical numbers of action requests per part."""
    rng = np.random.default_rng(SEED)
    for r in rows:
        r["identity"] = bool(r["matched"] and r["h"] != r["alt_h"])
        r["agent"] = bool(r["h"] and not r["identity"] and np.prod(r["votes"]) <= 0)
        r["random"] = r["margin"] = False
    for part in ("hand", "foot", "leg"):
        eligible = [r for r in rows if r["part"] == part and r["h"] and not r["identity"]]
        budget = sum(r["agent"] for r in eligible)
        for r in sorted(eligible, key=lambda v: (v["confidence"], v["i"]))[:budget]:
            r["margin"] = True
        for i in rng.choice(len(eligible), budget, replace=False):
            eligible[i]["random"] = True


def run(lower, hands, qwen, base, previous, out):
    for root, key in ((lower/"data", "lower"), (hands/"data", "hands"),
                      (qwen/"blind", "qwen"), (base/"inputs", "index"),
                      (base/"decode", "decode"), (previous/"blind", "body")):
        seal(root, SOURCES[key])
    body = array(previous/"blind/body.npz")
    source = load(base/"inputs/rows.json")
    positions = {int(i): j for j, i in enumerate(body["ids"])}
    by_photo = {r["photo"]["sha"]: r for r in source}
    decisions = {v["i"]: v for v in load(base/"decode/decisions.json")}
    require(len(positions) == len(by_photo) == len(decisions) == 609, "unique source")
    rows = []
    for hand, folder, initial, updated in ((True, hands, "original", "recover"),
                                            (False, lower, "frame", "question")):
        raw, diag, anon = [read(folder/"data"/(k+".jsonl")) for k in ("raw", "diagnostics", "anonymous")]
        old, new = [{k: array(qwen/"blind"/f"{branch}_{k}.npz") for k in ("q4", "q8")}
                    for branch in (initial, updated)]
        for n, (v, d, a) in enumerate(zip(raw, diag, anon, strict=True)):
            r = by_photo[v["sha"]]
            i, h = r["i"], r["h"]
            slot = positions[i]
            p = decisions[i]
            require((r["part"] == "hand") == hand and h == body["h"][slot]
                    and p["pred"]["EQ"] == body["intern_E"][slot], "record order")
            reason, xy, left = choices(hand, d, a)
            require(not xy or (left in (0, 1) and xy[0][0] < xy[1][0]), "pair")
            alt = 1 - 2 * left if xy else 0
            restored = bool(not h and alt)
            associated = matched(r["xy"], xy, r["photo"]["size"])
            alt_answers = {}
            for k in old:
                x, y = old[k], new[k]
                require(i == x["index"][n] == y["index"][n] and h == x["h"][n], "Qwen order")
                if h:
                    require(sign(x["u"][n].mean()) * h == body[k+"_L"][slot], "L replay")
                else:
                    require(alt == y["h"][n], "recovery mapping")
                if restored:
                    alt_answers[k] = int(sign(y["u"][n].mean()) * alt)
            pair = "EQ" if h else "D"
            rows.append(dict(i=i, part=r["part"], photo=r["photo"], question=r["question"],
                             options=r["options"], h=h, xy=r["xy"], reason=reason, alt_h=alt,
                             alt_xy=xy, recovered=restored, matched=associated, qwen=alt_answers,
                             E=p["pred"][pair], votes=p["votes"][pair], tokens=p["costs"][pair],
                             confidence=float(abs(np.mean(p["strength"][pair])))))
    rows.sort(key=lambda r: positions[r["i"]])
    same([r["i"] for r in rows], body["ids"], "complete cohort")
    require(Counter(r["part"] for r in rows if r["recovered"]) ==
            dict(hand=6, foot=24, leg=12), "historical coverage")
    requests(rows)
    out.mkdir()
    dump(out/"rows.json", rows)
    stats = {k: sum(bool(r[k]) for r in rows)
             for k in ("h", "recovered", "matched", "identity", "agent", "margin", "random")}
    dump(out/"seal.json", dict(files={"rows.json": digest(out/"rows.json")}, version=versions(),
                               stats=stats, seed=SEED))
    print(stats, digest(out/"seal.json"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("paths", nargs=6, type=Path)
    run(*cli.parse_args().paths)
