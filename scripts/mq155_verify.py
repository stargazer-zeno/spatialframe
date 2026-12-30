"""Second calculation for the main MQ155 contrasts using sealed inputs and stdlib.

python -B scripts/mq155_verify.py MQ154_PAIRS MQ154_DETECT BLIND SCORED NEW_JSON
Checks selected candidate pairs and primary matches from the archived box arrays.
"""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import combinations
import json
import math
from pathlib import Path


def intersection(a, b):
    return math.prod(max(min(a[i+2], b[i+2])-max(a[i], b[i]), 0) for i in range(2))


def overlap(a, b):
    n = intersection(a, b)
    return n/(intersection(a, a)+intersection(b, b)-n)


def distance(a, b):
    return math.hypot(*(a[i]+a[i+2]-b[i]-b[i+2] for i in range(2)))/2


def choose(actors, objects, weighted):
    if min(len(objects), len(actors)) < 2:
        return list(range(min(2, len(actors))))
    def value(pair):
        p, q = [actors[i] for i in pair]
        scores = []
        for x, y in (objects[:2], objects[:2][::-1]):
            fraction = intersection(p, x)/intersection(x, x)+intersection(q, y)/intersection(y, y)
            scores.append((fraction if weighted else 0, -distance(p, x)-distance(q, y)))
        return max(scores)
    return list(max(combinations(range(len(actors)), 2), key=value))


def horizontal(pair, obj, refs, truth):
    owner, right = [], []
    for i, ref in enumerate(refs):
        hits = [j for j, p in enumerate(pair) if overlap(p, ref) >= .5 and
                all(overlap(p, ref)-overlap(q, ref) >= .1-1e-12 for q in pair if q != p)]
        owner.append(hits[0] if len(hits) == 1 else None)
    if owner[0] == owner[1]:
        owner = [None, None]
    for i, idx in enumerate(owner):
        if idx is None or len(pair) < 2 or len(obj) < 2:
            right.append(0)
            continue
        def sign(a, b):
            return a[0]+a[2]-b[0]-b[2]
        diff = sign(pair[idx], pair[1-idx])*sign(obj[0], obj[1])
        b = obj[int(diff < 0)]
        right.append(int(diff != 0 and overlap(b, truth[i]) >= .5
                         and overlap(b, truth[i]) > overlap(b, truth[1-i])))
    return [int(j is not None) for j in owner], right


def exact(wins, losses):
    n = wins+losses
    return min(1., 2*sum(math.comb(n, i) for i in range(min(wins, losses)+1))/2**n)


def load(path, pin):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != pin:
        raise ValueError("seal mismatch "+path.name)
    return json.loads(raw)


def run(pairs, detect, blind, scored, out):
    if not __debug__:
        raise ValueError("verification requires assertions")
    manifest = load(pairs/"seal.json", "736e8bfdc665f5d698137d507bb137bcf27fe1322d8f9da2a8c80d40f4d7f302")
    panel, given, targets = [load(pairs/k, manifest["files"][k])
                             for k in ("panel.json", "given.json", "truth.json")]
    choices = load(blind/"choices.json", "46d2a399381436f1f3b49fbf35a25c16830a8daea263d25435934b32cc403e54")
    # Bind the two outputs directly. Archival receipts also identify the code version.
    detail = load(scored/"details.json", "9da4546e5297b0c58a9e1a8944a19962a104c555a8707898388a09a4e63604c6")
    summary = load(scored/"summary.json", "2b972c0d5e686ce3470164c376f7e0241cf0f6733e51936c4e7b6f902edb397e")
    assert summary["n"] == 48
    raw = (detect/"raw.jsonl").read_bytes()
    assert sha256(raw).hexdigest() == "151ea270278a28a9a656d786d776ed4c7d2d0afe7978bab0c67d13678a092aeb"
    diff, gains, harms = Counter(), Counter(), Counter()
    pairs_changed = Counter()
    pool = Counter()
    assert len(panel) == len(choices) == len(detail) == 48
    for req, pred, data in zip(panel, choices, map(json.loads, raw.splitlines()), strict=True):
        assert req["sha"] == pred["sha"] == data["sha"]
        i = req["index"]
        r, t, check = given[i], targets[i], detail[str(i)]["policies"]
        people, objects = data["actors"]["boxes"], data["objects"]["boxes"]
        assert people == pred["people"] and objects == pred["objects"]
        points = {}
        def supports(candidates):
            return all(any(overlap(b, target) >= .5 and overlap(b, target) > overlap(b, other)
                           for b in candidates) for target, other in ((t["target"][0], t["target"][1]),
                                                                     (t["target"][1], t["target"][0])))
        pool["both_in_pool"] += supports(objects)
        pool["both_in_top_two"] += supports(objects[:2])
        for k, idx in (("score", list(range(len(people[:2])))),
                       ("nearest", choose(people, objects, False)), ("support", choose(people, objects, True))):
            assert idx == pred["choices"][k]["indices"] == check[k]["indices"]
            actors = [people[j] for j in idx]
            who, hits = horizontal(actors, objects, r["people"], t["target"])
            assert who == check[k]["persons"] and hits == check[k]["horizontal"]["items"]
            assert min(hits) == check[k]["horizontal"]["both"]
            points[k] = hits
            pool[k+"_pair_with_top_two"] += min(who) and supports(objects[:2])
        for k in ("score", "nearest"):
            delta = min(points["support"])-min(points[k])
            diff[k+"_gain"] += int(delta == 1)
            diff[k+"_loss"] += int(delta == -1)
        if min(points["support"]) > min(points["score"]):
            gains[r["noun"]] += 1
            pairs_changed["fixed_actor_pair"] += int(not check["score"]["pair"] and check["support"]["pair"])
            pairs_changed["also_nearest"] += min(points["nearest"])
        for slot in range(2):
            if points["score"][slot] > points["support"][slot]:
                harms[r["noun"]] += 1
                pairs_changed["single_lost_actor"] += int(not check["support"]["persons"][slot])
    data = dict(n=len(choices), pool=pool, discordance=diff, added_pairs=gains, lost_people=harms,
                transitions=pairs_changed,
                exact_two_sided={k: exact(diff[k+"_gain"], diff[k+"_loss"]) for k in ("score", "nearest")})
    with out.open("x") as f:
        json.dump(data, f, indent=2, sort_keys=True)
        f.write("\n")
    print("MATCH", data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in "pairs detect blind scored out".split():
        parser.add_argument(key, type=Path)
    run(**vars(parser.parse_args()))
