"""Score locked MQ127 coordinates and fixed contact hands on VISOR train.

python -B scripts/mq127_score.py RUN PIN MQ126 MQ106 MQ88 MQ105 NEW_JSON
Training references, pairing and the 99-question diagnostic enter only here.
"""
import argparse
from pathlib import Path
from mq8_data import digest, dump
from mq23_join import iou
from mq77_inputs import load, seal
from mq77_policy import require
from mq106_inputs import REGISTRY, PAIR
from mq107_detect import INPUT
from mq107_score import match, convert
from mq108_check import object_ok
from mq126_score import paired
import mq127_replay as replay

PRIOR = "af85d2df0e360c91f66c27222babfe1f26cb6d242cce87b89c5ad02e98b0aa9c"
KEYS = replay.KEYS
TESTS = (("PT", "M"), ("PT", "F"), ("PT", "Q"), ("PT", "W5"), ("W5", "M"),
         ("W5", "F"), ("W5", "Q"), ("Q", "M"), ("F", "M"))


def measure(out, r, obj, ref, gold):
    mapping, _ = match(r["regions"]["same"], ref["hands"])
    hand = int(convert({"slot": out["slot"]}, mapping)["slot"] == gold)
    gt = obj["box"]
    scores = {k: iou(b, gt) if b else 0. for k, b in out["boxes"].items()}
    success = {k: int(object_ok(out["boxes"][k], gt)) for k in KEYS}
    require(all(success[k] == (scores[k] >= .5) for k in KEYS), "IoU boundary")
    best = max((iou(b, gt) for b in r["boxes"]), default=0.)
    return dict(hand=hand, success=success, iou=scores, paid=out["cost"], best=best)


def collect(run, pin, previous, source, registry, pairing):
    meta = seal(run/"blind", pin)
    lock = seal(run/"selected", meta["selected"])
    require(meta["code"] == digest(Path(replay.__file__)) and meta["base"] == replay.OUTPUTS
            and lock["code"] == digest(Path(replay.routes.__file__))
            and lock["protocol"] == digest(replay.routes.PLAN), "sealed sources")
    seal(previous/"selected", replay.routes.ROUTES)
    seal(source/"visor", INPUT)
    refs = load(registry/"data/rows.json", REGISTRY)
    pairs = [tuple(map(tuple, g)) for g in load(pairing/"contact/pairs.json", PAIR)]
    people = {q: refs[q[0]]["person"] for g in pairs for q in g}
    require(len(pairs) == 397 and len(people) == 794 and len(set(people.values())) == 23
            and all(people[a] == people[b] for a, b in pairs), "denominator")
    files = [run/"blind/outputs.json", previous/"selected/routes.json",
             source/"visor/prompts.json", source/"visor/join.json"]
    data = {}
    for o, r, obj, link in zip(*map(load, files), strict=True):
        i, j = q = link["i"], link["j"]
        require(o["sha"] == r["sha"] == obj["sha"] and q not in data and q in people, "identity")
        data[q] = measure(o, r, obj, link, refs[i]["gold"][j])
    require(len(data) == 764 and sum(a in data and b in data for a, b in pairs) == 382, "availability")
    for q in people:
        if q not in data:
            data[q] = dict(hand=0, paid=0, success=dict.fromkeys(KEYS, 0), iou=dict.fromkeys(KEYS, 0.), best=0.)
    return pairs, people, data


def panel(groups, data, people):
    owners = [people[g[0]] for g in groups]
    right = [int(all(data[q]["hand"] for q in g)) for g in groups]
    obj = {k: [int(all(data[q]["success"][k] for q in g)) for g in groups] for k in KEYS}
    joint = {k: [x*y for x, y in zip(v, right, strict=True)] for k, v in obj.items()}
    scores = {k: dict(object=sum(obj[k]), hand=sum(right), joint=sum(joint[k])) for k in KEYS}
    changes = {b+"-"+a: dict(object=paired(obj[a], obj[b], owners, False),
                             joint=paired(joint[a], joint[b], owners, True)) for a, b in TESTS}
    return dict(n=len(groups), hits=scores, changes=changes)


def detail(rows):
    return dict(n=len(rows), paid=sum(r["paid"] for r in rows),
                joint={k: sum(r["success"][k] for r in rows) for k in KEYS})


def breakdown(data):
    right = [r for r in data if r["hand"]]
    no = [r for r in right if r["best"] < .5]
    return dict(absent=detail(no), zero=detail([r for r in no if r["best"] == 0]),
                below_quarter=detail([r for r in no if 0 < r["best"] < .25]),
                quarter_to_half=detail([r for r in no if r["best"] >= .25]),
                available=detail([r for r in right if r["best"] >= .5 and not r["success"]["PT"]]),
                correct=detail([r for r in right if r["success"]["PT"]]))


def at_cost(data):
    paid = [r for r in data if r["paid"]]
    require(len(paid) == 320, "cost")
    def change(k, joint):
        base = [v["success"]["PT"]*(v["hand"] if joint else 1) for v in paid]
        current = [v["success"][k]*(v["hand"] if joint else 1) for v in paid]
        return paired(base, current, None, False)
    return {k: dict(mean_iou=sum(v["iou"][k] for v in paid)/len(paid),
                    improved=sum(v["iou"][k] > v["iou"]["PT"] for v in paid),
                    degraded=sum(v["iou"][k] < v["iou"]["PT"] for v in paid),
                    object=change(k, False), joint=change(k, True)) for k in KEYS}


def main(run, pin, previous, source, registry, pairing, out):
    pairs, people, data = collect(run, pin, previous, source, registry, pairing)
    old = load(previous/"results.json", PRIOR)
    result = dict(protocol=digest(replay.routes.PLAN), seed=20261227, previous=PRIOR, pin=pin,
                  code=digest(Path(__file__)), evidence_verified=False, split="exposed_visor_train")
    for name, units in (("queries", [(q,) for g in pairs for q in g]), ("pairs", pairs)):
        r = panel(units, data, people)
        require(all(r["hits"][k] == old[name]["hits"][k] for k in ("PT", "W5")), "baselines")
        result[name] = r
        print(name, r["hits"], r["changes"]["M-PT"])
    d = breakdown(data.values())
    require([d[k]["n"] for k in ("absent", "available", "correct", "zero", "below_quarter",
            "quarter_to_half")] == [99, 23, 261, 17, 51, 31], "MQ126 strata")
    result.update(detail=d, paid=at_cost(data.values()))
    dump(out, result)
    print(d["absent"], result["paid"]["M"])
    print(digest(out))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "pin", "previous", "source", "registry", "pairing", "out"):
        parser.add_argument(name, type=str if name == "pin" else Path)
    main(**vars(parser.parse_args()))
