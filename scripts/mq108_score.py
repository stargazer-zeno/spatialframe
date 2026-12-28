"""Score fully automatic MQ108 decisions and account for missed objects and hands.

python -B scripts/mq108_score.py RUN BLIND_PIN MQ106 MQ88 MQ105 NEW
Reference data enter after the blind decisions and routing mask have been sealed.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from mq8_data import digest, dump
from mq23_join import iou
from mq77_inputs import load, seal
from mq77_policy import require
from mq89_stats import compare
from mq106_inputs import PAIR, REGISTRY, SEED
from mq107_detect import INPUT
from mq107_score import match, convert
import mq108_read as reader

CONTRASTS = (("local_S", "same_S"), ("local_V", "same_V"), ("local_B", "same_B"),
             ("local_S", "local_B"), ("local_V", "local_B"), ("local_S", "local_V"),
             ("local_S", "arm_S"), ("local_S", "local_D"))


def kind(name):
    return "slash" if "/" in name else ("compound" if " " in name else "single")


def object_flags(raw, truth):
    """Evaluate a frozen selection. Pool statistics never choose the candidate."""
    boxes = raw["boxes"]
    def hit(b):
        return iou(b, truth) >= .5
    stats = dict(total=True, decoded=bool(raw["raw"]), retained=bool(boxes),
                 multiple=len(boxes) > 1, first=bool(boxes and hit(boxes[0])),
                 pool=any(map(hit, boxes)), raw_hit=any(hit(x["box"]) for x in raw["raw"]))
    if not boxes:
        reason = "filtered" if raw["raw"] else "no_decoded_box"
    elif not stats["first"]:
        reason = "later_only" if stats["pool"] else "no_retained_match"
    else:
        reason = "correct"
    return stats, reason


def resolve(row, hands, y, ok):
    hand, strict = {}, {}
    chosen, identity = match(row["regions"]["same"], hands)
    single, armid = match(row["regions"]["arm"], hands)
    for mode in reader.OPTIONS:
        votes = row["obs"][mode]["votes"]
        slots, order = (single, armid) if mode == "arm" else (chosen, identity)
        hand.update({mode+"_"+k: v for k, v in convert(votes, slots).items()})
        strict.update({mode+"_"+k: v*order if ok else 0 for k, v in votes.items()})
    joint = hand.copy() if ok else dict.fromkeys(hand, 0)
    if not ok:
        failure = "object"
    elif not row["regions"]["same"]:
        failure = "no_two_hands"
    elif y not in chosen:
        failure = "missing_match"
    elif not row["obs"]["local"]["votes"]["S"]:
        failure = "unresolved"
    elif joint["local_S"] != y:
        failure = "wrong_choice"
    else:
        failure = "correct"
    return dict(hand=hand, strict=strict, joint=joint), failure, bool(ok and y in chosen)


def context(run, pin, previous, registry, pairing):
    folder = run/"blind"
    meta = seal(folder, pin)
    require(meta["code"] == digest(Path(reader.__file__)) and meta["plan"] == digest(reader.PLAN)
            and meta["routing"] == digest(reader.ROUTE), "predictions")
    ids = meta["inputs"]
    seal(run/"names", ids["names"])
    seal(run/"objects2_raw", ids["objects"])
    requests = load(run/"names/requests.json")
    index = load(run/"names/index.json")
    raw = [json.loads(line) for line in (run/"objects2_raw/raw.jsonl").read_text().splitlines()]
    outcomes = load(folder/"votes.json")
    seal(previous/"visor", INPUT)
    truth = load(previous/"visor/prompts.json")
    links = load(previous/"visor/join.json")
    rows = load(registry/"data/rows.json", REGISTRY)
    pairs = [tuple(map(tuple, g)) for g in load(pairing/"contact/pairs.json", PAIR)]
    require(len(pairs) == 397 and len({q for g in pairs for q in g}) == 794, "groups")
    plans = {k: {} for k in ("joint", "strict", "hand")}
    by_name, by_query, failures, reasons = defaultdict(Counter), {}, Counter(), Counter()
    for req, key, item, det, ref, link in zip(requests, index, outcomes, raw, truth, links, strict=True):
        i, j = q = tuple(key)
        require(q == (link["i"], link["j"]) and req["noun"] == rows[i]["targets"][j]["name"]
                and req["sha"] == item["sha"] == det["sha"] == ref["sha"] and q not in by_query,
                "alignment")
        flags, why = object_flags(det, ref["box"])
        require(item["target"] == (det["boxes"][0] if det["boxes"] else None), "top")
        for part in ("all", kind(req["noun"])):
            by_name[part].update(flags)
        reasons[why] += 1
        paths, failure, reachable = resolve(item, link["hands"], rows[i]["gold"][j], flags["first"])
        failures[failure] += 1
        for k, pred in paths.items():
            plans[k][q] = pred
        by_query[q] = dict(**flags, reachable=reachable, dual=bool(item["regions"]["same"]),
                           eligible=item["route"]["eligible"], sha=item["sha"], route=item["route"])
    full = [g for g in pairs if all(q in by_query for q in g)]
    require(len(by_query) == 764 and len(full) == 382, "complete")
    for g in pairs:
        for q in g:
            for table in plans.values():
                if q not in table:
                    table[q] = dict.fromkeys(next(iter(table.values())), 0)
    both = {key: sum(all(by_query[q][key] for q in g) for g in full)
            for key in ("decoded", "retained", "pool", "first", "reachable", "dual", "eligible")}
    summary = dict(lexicon=len({a["noun"] for a in requests}), by_format=dict(by_name),
                   objects=dict(reasons), local_S=dict(failures), pairs=both, missing_pairs=15)
    return rows, pairs, plans, by_query, summary, meta


def score(run, pin, previous, registry, pairing, out):
    rows, pairs, plans, info, summary, meta = context(run, pin, previous, registry, pairing)
    metrics = {}
    for k, table in plans.items():
        tests = CONTRASTS if k == "joint" else CONTRASTS[:2]
        metrics[k] = dict(pairs=compare(rows, table, pairs, tests, boot=True),
                          queries=compare(rows, table, [(q,) for g in pairs for q in g], tests, boot=True))
        print(k, metrics[k]["pairs"]["hits"], metrics[k]["queries"]["hits"])
    panel = metrics["joint"]
    require(summary["local_S"].get("correct", 0) == panel["queries"]["hits"]["local_S"]
            and sum(summary["local_S"].values()) == sum(summary["objects"].values()) == 764, "tally")
    for key in ("total", "first", "reachable"):
        subset = [g for g in pairs if all(info.get(q, {}).get(key, False) for q in g)]
        if subset:
            metrics[key] = compare(rows, plans["joint"], subset, CONTRASTS)
    d = panel["pairs"]["changes"]["local_S-same_S"]
    dump(out, dict(code=digest(Path(__file__)), seal=pin, plan=meta["plan"], seed=SEED,
                   capture=meta["capture"], coverage=summary, metrics=metrics, passed=d["net"] > 0))
    print(out.resolve(), "397 pairs", d, summary)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run", type=Path)
    cli.add_argument("pin")
    cli.add_argument("paths", nargs=4, type=Path)
    a = cli.parse_args()
    score(a.run, a.pin, *a.paths)
