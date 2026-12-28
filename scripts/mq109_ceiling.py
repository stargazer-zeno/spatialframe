"""Post-label ceilings on the MQ108 stock of detections, before any MQ109 proposal choice.

python -B scripts/mq109_ceiling.py MQ108 MQ106 MQ88 MQ105 NEW_JSON
Only aggregate limits are saved. This executable is never imported by selection.
"""
import argparse
from collections import Counter
from pathlib import Path

from mq8_data import dump
from mq77_inputs import load, seal
from mq77_policy import require
from mq106_inputs import REGISTRY, PAIR
from mq107_detect import INPUT
from mq107_check import hit
from mq107_score import match
from mq108_check import object_ok
from mq108_inputs import detections

NAMES = "83c0a0100ebf76ff7ad4849a51510bf84fb0acc229d82d6a184e95680954bc80"
OBJECTS = "6f4f55fbb6470653afe66ebe624569d97e6115e1ddc8260149b9a5699786606f"
BLIND = "0d1b1899e216a22b1e12ab559b1fab97879d6864c4a8830c2daf2814ef6c674c"


def run(old, prior, registry, paired, out):
    seal(old/"blind", BLIND)
    seal(prior/"visor", INPUT)
    votes = load(old/"blind/votes.json")
    truth = load(prior/"visor/prompts.json")
    refs = load(prior/"visor/join.json")
    rows = load(registry/"data/rows.json", REGISTRY)
    groups = load(paired/"contact/pairs.json", PAIR)
    _, raw, _ = detections(old/"names", NAMES, old/"objects2_raw", OBJECTS)
    lookup = {}
    for v, obj, ref, r in zip(votes, truth, refs, raw, strict=True):
        q = i, j = ref["i"], ref["j"]
        require(obj["sha"] == v["sha"] == r["sha"] and q not in lookup, "photo")
        y = rows[i]["gold"][j]
        correct = [object_ok(b, obj["box"]) for b in r["boxes"]]
        hands = v["regions"]["same"]
        valid = [hit(h, ref["hands"], y) for h in hands]
        slot = v["obs"]["local"]["votes"]["S"]
        ready = dict(obj=True, both=any(valid), strict=bool(match(hands, ref["hands"])[1]),
                     fixed_slot=bool(slot and valid[int(slot == 1)]))
        lookup[q] = {k+"_"+key: bool(ok and good) for k, ok in ready.items()
                     for key, good in (("first", any(correct[:1])), ("pool", any(correct)))}
    require(len(lookup) == 764 and len(groups) == 397, "source")
    complete = [[lookup[tuple(q)] for q in g] for g in groups if all(tuple(q) in lookup for q in g)]
    require(len(complete) == 382, "pairs")

    def totals(units):
        return {k: sum(all(item[k] for item in group) for group in units)
                for k in next(iter(lookup.values()))}

    counts = Counter(sum(not item["obj_first"] for item in g) for g in complete
                     if all(item["both_pool"] for item in g))
    data = dict(pairs=totals(complete), queries=totals([[v] for v in lookup.values()]),
                missed_positions={str(k): v for k, v in counts.items()},
                retained=sum(len(r["boxes"]) for r in raw), source=BLIND)
    require(data["pairs"]["fixed_slot_first"] == 49 and data["pairs"]["both_first"] == 86,
            "published totals")
    dump(out, data)
    print(out.resolve(), data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("paths", nargs=5, type=Path)
    run(*p.parse_args().paths)
