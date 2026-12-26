"""Joint actor and side audit on training annotations, no image inference.

python -B scripts/mq44_actors.py HAKE HALPE MQ23 MQ16_PLAN MQ37_RUN NEW
Save private scored records in NEW and a separate aggregate summary.
"""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

from mq8_data import digest, dump
from mq16_fit import require
from mq23_join import iou, valid
from mq31_audit import interval
from mq32_subject import POLICIES, center, rank
from mq38_run import questions, scope
from mq38_source import PINS, SEALS, read, rebuild

METHODS = (*POLICIES, "joint", "wrist", "given")
ROWS = {"main": "470600106a077ec4596ada4898a4399ee6be7033d34a58f258540096d5dcab37",
        "offset": "49c9411965e7f11629448ec2d34e89aefde3bfe65a93ff0dd00b53149dd46414"}


def cost(point, obj):
    x, y = point
    a, b, c, d = obj
    u, v = center(obj)
    return max(a-x, x-c, 0)**2 + max(b-y, y-d, 0)**2, (x-u)**2 + (y-v)**2


def choose(options, obj, key="hands"):
    """Score anonymized point slots. Tied owners or tied sides stay unresolved."""
    values = [(cost(p, obj), i, s) for i, person in options
              for s, p in enumerate(person[key]) if p is not None]
    if not values:
        return None, None
    best = min(x[0] for x in values)
    tied = [(i, s) for score, i, s in values if score == best]
    if len({i for i, _ in tied}) > 1:
        return None, None
    return tied[0][0], tied[0][1] if len(tied) == 1 else None


def predict(people, size, obj):
    boxes = [p["box"] for p in people]
    result = {}
    for method in POLICIES:
        b = rank(boxes, size, method, obj)
        if b is None:
            result[method] = None, None
        else:
            i = boxes.index(b)
            result[method] = i, choose([(i, people[i])], obj)[1]
    result["joint"] = choose(enumerate(people), obj)
    result["wrist"] = choose(enumerate(people), obj, "points")
    return result


def object_groups(hoi, images, offset):
    seen = defaultdict(set)
    for name, im in images.items():
        for item in im["labels"]:
            noun = hoi[item["hoi_id"]][0]
            size = item["width"], item["height"]
            x, y, u, v = item["object_bbox"]
            b = x-offset, y-offset, u, v
            if valid(b, *size):
                seen[name, size, noun].add(b)
    return seen


def evaluate(r, people, objects):
    name, size, obj = r["photo"], r["size"], r["obj"]
    group = [p for p in people[name] if p["size"] == size and valid(p["box"], *size)]
    require(len(group) == r["people"] >= 2, "candidate count")
    inputs = [{k: p[k] for k in ("box", "hands", "points")} for p in group]
    pred = predict(inputs, size, obj)
    target, = [i for i, p in enumerate(group) if p["person"] == r["person"]]
    require(inputs[target]["box"] == r["box"], "target mismatch")
    pred["given"] = target, choose([(target, inputs[target])], obj)[1]
    other = [iou(p["box"], r["box"]) for i, p in enumerate(inputs) if i != target]
    same = objects[name, size, r["name"]]
    require(obj in same, "missing object")
    return dict(photo=name, noun=r["name"], n=len(inputs), target=target, side=r["side"],
                separate=max(other) < .3, complete=all(None not in p["hands"] for p in inputs),
                clustered=min(iou(obj, b) for b in same) >= .5, pred=pred)


def describe(rows):
    counts = {m: Counter() for m in METHODS}
    delta = defaultdict(list)
    for row in rows:
        both = {}
        for m, (i, s) in row["pred"].items():
            actor, side = i == row["target"], s == row["side"]
            both[m] = actor and side
            counts[m].update(dict(answer=s is not None, actor=actor, side=side,
                                  both=both[m], wrong_actor_side_hit=side and not actor))
        delta[row["photo"]].append(int(both["joint"])-int(both["overlap"]))
    diff = Counter(v for seq in delta.values() for v in seq)
    return dict(n=len(rows), photos=len(delta), methods=counts, gains=diff[1],
                losses=diff[-1], paired=interval(delta))


def run(hake, halpe, original, plan, prior, out):
    require(__debug__, "checks required")
    held, states = questions(plan, prior)
    source = read(hake, halpe)
    people, hoi, images = source
    out.mkdir()
    results = {}
    for key in SEALS:
        cohort, flow = rebuild(source, original/key, key)
        dump(out/(key+"_rows.json"), cohort)
        require(digest(out/(key+"_rows.json")) == ROWS[key], "MQ38 cohort drift")
        objects = object_groups(hoi, images, int(key == "offset"))
        rows = [evaluate(r, people, objects) for r in cohort if r["people"] >= 2]
        dump(out/(key+"_pred.json"), rows)
        groups = {"multi": rows}
        for k in ("separate", "complete", "clustered"):
            groups[k] = [r for r in rows if r[k]]
        stats = {}
        for k, sub in groups.items():
            _, words = scope(held, states, {r["noun"] for r in sub})
            stats[k] = dict(lexical=words, **describe(sub))
        results[key] = dict(total=len(cohort), single=len(cohort)-len(rows),
                            flow=flow, groups=stats)
        print(key, len(cohort), stats["multi"])
    dump(out/"summary.json", results)
    dump(out/"seal.json", dict(inputs=PINS, original=SEALS, rows=ROWS,
                               files={f.name: digest(f) for f in sorted(out.glob("*.json"))}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("hake", "halpe", "original", "plan", "prior", "out"):
        parser.add_argument(arg, type=Path)
    run(**vars(parser.parse_args()))
