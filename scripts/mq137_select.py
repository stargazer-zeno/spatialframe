"""Bind rejected MQ136 questions to original detections and measure every person.

python -B scripts/mq137_select.py MQ16 MQ33 MQ134 MQ135 MQ136 NEW
Produce private observations with one-based box indices and public coverage. No labels.
"""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from mq8_data import digest, dump, read
from mq30_data import plan
from mq32_subject import route
from mq33_routing import MAX_PEOPLE, regions, choose
from mq61_score import array
from mq77_inputs import seal
from mq77_policy import require
from mq79_prepare import parse
from mq105_prepare import SOURCES
from mq134_lock import selection
from mq135_select import observe
import mq136_select as previous

PROTOCOL = Path(__file__).resolve().parents[1]/"reports/mq137_people/protocol.md"
BEFORE = "ef27aca108e14c05f8ea090cf1695b436d3dac0e8d428d9678c640c28375c7b8"
ARMS = ("S", "A", "C")
same = np.testing.assert_array_equal


def history(base, last):
    d = selection(base, previous.PRIOR)
    meta = seal(last/"selected", BEFORE)
    require(meta["code"] == digest(Path(previous.__file__)) and meta["plan"] == digest(previous.PLAN)
            and meta["previous"] == previous.PRIOR and meta["raw"] == SOURCES["lower"], "archive")
    z = array(last/"selected/observations.npz")
    same(z["ids"], d["ids"])
    same(z["direction"], d["eligible"] & (d["code"] == "depth"))
    same(z["box"][z["direction"]], d["index"][z["direction"]])
    return d, z


def eligible(direction, box, pol, n):
    """Count all detections after suppression, not just the first eight archived crops."""
    return direction & (box < 0) & (pol != 0) & (n >= 1) & (n <= MAX_PEOPLE)


def measure(q, pts, size, part, polarity):
    require(polarity in (-1, 1), "undetermined direction")
    mapping, low, _, state = previous.project(pts, size, part)
    if mapping:
        return int(low*polarity), state
    higher = observe(q, pts, size)[2]
    return (-int(higher*polarity), "height") if higher else (0, state)


def resolve(arm, number, largest, request):
    """Charge all requested crops even after the first veto. Never consult a runner-up."""
    require(arm in ARMS and 1 <= number <= MAX_PEOPLE, "request")
    require(largest == -1 or 1 <= largest <= number, "largest index")
    if arm == "S":
        boxes = [1] if number == 1 else []
    elif arm == "A":
        boxes = [largest] if largest > 0 else []
    else:
        boxes = list(range(1, number+1))
    votes = [request(k) for k in boxes]
    require(all(x in (-1, 0, 1) for x in votes), "body side")
    vote = votes[0] if votes and len(set(votes)) == 1 else 0
    return int(vote), boxes


def scopes(z, t):
    ref = z["direction"] & (z["box"] < 0)
    live = t["live"]
    multi = live & (z["people"] > 1)
    missing = live & ((t["kind"] != "") & (t["side"] == 0)).any(1)
    conflict = live & (t["side"] > 0).any(1) & (t["side"] < 0).any(1)
    return dict(all=z["ids"] >= 0, direction=z["direction"], rejected=ref, barred=ref & ~live,
                live=live, single=live & ~multi, multi=multi, partial=missing & t["side"].any(1),
                empty=live & ~t["side"].any(1), conflict=conflict, missing_only=multi & missing & ~conflict,
                conflict_only=multi & conflict & ~missing, both=multi & conflict & missing,
                unanimous=multi & ~conflict & ~missing, largest_only=multi & (t["A"] != 0) & (t["C"] == 0),
                **{"support_"+a: t[a] != 0 for a in ARMS})


def describe(d, z, t, mask):
    def hist(x):
        return dict(Counter(map(str, x)))
    def arm(key):
        m = mask & (t[key] != 0)
        used = t["ask_"+key][mask]
        return dict(calls=int(used.sum()), accepted=int(m.sum()), groups=len(set(d["group"][m])),
                    kinds=hist(t["kind"][mask][used]), input_free=int((m & (d["route"] == "single")).sum()))
    valid = mask & t["live"]
    return dict(n=int(mask.sum()), groups=len(set(d["group"][mask])),
                parts=hist(d["part"][mask]), routes=hist(d["route"][mask]),
                rejected_by=hist(d["reason"][mask & z["direction"] & (z["box"] < 0)]),
                ties=int((valid & (t["area"] < 0)).sum()), negative=int((valid & (z["pol"] < 0)).sum()),
                overflow=int((mask & (z["people"] > MAX_PEOPLE)).sum()),
                unknown=int((mask & z["direction"] & (z["pol"] == 0)).sum()),
                policies={k: arm(k) for k in ARMS})


def main(source, lower, base, ctrl, last, out):
    d, z = history(base, last)
    seal(ctrl/"selected", previous.BEFORE)
    before = array(ctrl/"selected/observations.npz")
    same(before["ids"], d["ids"])
    public, _, _, parts = plan(source)
    seal(lower/"data", SOURCES["lower"])
    raw = {r["sha"]: r for r in read(lower/"data/raw.jsonl")}
    require(len(raw) == 369, "lower-body capture")
    rejected = z["direction"] & (z["box"] < 0)
    live = eligible(z["direction"], z["box"], z["pol"], z["people"])
    shape = (len(live), MAX_PEOPLE)
    t = dict(ids=d["ids"], live=live, area=np.full(len(live), -1, int),
             side=np.zeros(shape, int), kind=np.full(shape, "", "U10"),
             **{k: np.zeros(len(live), int) for k in ARMS},
             **{"ask_"+k: np.zeros(shape, bool) for k in ARMS})
    for i in np.flatnonzero(rejected):
        idx = d["ids"][i]
        item = public[idx]
        q = item["question"]
        require(item["sha"] == d["sha"][i] and parts[idx] == d["part"][i]
                and parse(q)[1] == z["pol"][i], "row alignment")
        row = raw[item["sha"]]
        size = row["boxes"][0][2:]
        cue, noun = route(q)
        req = dict(cue=cue, noun=noun)
        boxes, info = regions(req, row["det"], size)
        j, why = choose("question", q, req, boxes, info)
        area, _ = choose("largest", q, req, boxes, info)
        require(not j and d["reason"][i] == why and before["area"][i] == (area or -1)
                and z["people"][i] == info["people"] and row["boxes"] == [list(x) for x in boxes]
                and np.shape(row["joints"]) == (len(boxes), 133, 3), "detection binding")
        if not live[i]:
            continue
        n = info["people"]
        require(n == len(boxes)-1, "incomplete detection set")
        t["area"][i] = area or -1
        for c in range(n):
            side, kind = measure(q, row["joints"][c+1], size, parts[idx], z["pol"][i])
            t["side"][i, c], t["kind"][i, c] = side, kind
        for arm in ARMS:
            vote, asks = resolve(arm, n, t["area"][i], lambda k: t["side"][i, k-1])
            t[arm][i] = vote
            for box in asks:
                t["ask_"+arm][i, box-1] = True
    masks = scopes(z, t)
    same([masks[k].sum() for k in ("all", "direction", "rejected", "live")], [609, 61, 29, 21])
    same(masks["unanimous"], masks["multi"] & (t["C"] != 0))
    report = {k: describe(d, z, t, m) for k, m in masks.items()}
    out.mkdir()
    np.savez(out/"observations.npz", **t)
    dump(out/"coverage.json", report)
    dump(out/"seal.json", dict(code=digest(Path(__file__)), plan=digest(PROTOCOL), previous=BEFORE,
         raw=SOURCES["lower"], files={k: digest(out/k) for k in ("observations.npz", "coverage.json")}))
    for k in ("live", "single", "multi"):
        print(k, report[k]["policies"])
    print({k: int(m.sum()) for k, m in masks.items()}, digest(out/"seal.json"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("paths", nargs=6, type=Path)
    main(*cli.parse_args().paths)
