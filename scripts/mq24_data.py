"""Prepare paired geometry from sealed MQ23 train joins. No MirrorQA answers.

Run python -B scripts/mq24_data.py MQ23 HALPE MQ16_PLAN MQ8 NEW.
Writes private rows, joint availability, lexical coverage and checksums.
"""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import re

from mq8_data import checked, digest, dump
from mq23_hands import mirror
from mq23_join import PINS, iou
from mq23_transfer import PREDICTIONS, verify

SEED = 20261226
SEALS = {"main": "fa1650e3822b5e2ba254360f631fda488dbea7d17b132bc23afb554f76c8644b",
         "offset": "c815d8420bc1c6755b35a3c7e12f237b9cb618a0844b3537ca38cb31bf2de2df"}
PROTOCOL = Path("reports/mq24_target/protocol.md")


def tokens(s):
    return tuple(re.findall(r"[a-z0-9]+", s.casefold()))


def names(q, vocab):
    words = tokens(q)
    return {n for n in vocab if any(words[i:i+len(tokens(n))] == tokens(n)
                                    for i in range(len(words)))}


def scope(plan, archive, vocab):
    hand, held = mirror(plan)
    verify(archive, {k: v for k, v in PREDICTIONS.items() if "/" not in k})
    images = checked(archive, "public.jsonl", "inputs.seal.json")
    poses = checked(archive, "regions.jsonl", "pose.seal.json")
    assert [r["id"] for r in images] == [r["id"] for r in poses]
    assert len(images) == 264 and sum(bool(p["points"]) for p in poses) == 200
    both = {p["id"] for p in poses if p["points"]}
    shared = {r["id"] for r in images} & held
    assert len(shared) == 177
    for r in images:
        if r["id"] in shared:
            assert all(r[k] == hand[r["id"]][k] for k in ("question", "sha"))
    matches = {k: names(hand[k]["question"], vocab) for k in held}

    def describe(ids):
        keys = set().union(*(matches[k] for k in ids))
        single = [k for k in ids if len(matches[k]) == 1]
        return dict(n=len(ids), nouns=len(keys), matched=sum(bool(matches[k]) for k in ids),
                    single=len(single), single_questions=len({hand[k]["question"] for k in single}),
                    multiple=sum(len(matches[k]) > 1 for k in ids))

    return set().union(*matches.values()), dict(held=describe(held), shared=describe(shared),
                                                 available=describe(shared & both))


def point(keypoints, j, size):
    x, y, score = keypoints[3*j:3*j+3]
    if score == 2 and 0 <= x < size[0] and 0 <= y < size[1]:
        return [x, y]
    return None


def candidates(k, size, left):
    """Drop side names, use wrist x order. Use bilateral availability only."""
    rows = []
    roots = Counter()
    for side in (left, 1-left):
        wrist = point(k, 9+side, size)
        elbow = point(k, 7+side, size)
        start = 94 + 21*side
        other = point(k, 10-side, size)
        if wrist is None or other is None:
            raise ValueError("missing expected wrist")
        root = point(k, start, size)
        if root is not None:
            a, b = math.dist(root, wrist), math.dist(root, other)
            roots["available"] += 1
            roots["nearer_same"] += int(a < b)
            roots["tie"] += int(a == b)
        dense = [p for j in range(start+1, start+21) if (p := point(k, j, size)) is not None]
        if elbow is not None and math.dist(wrist, elbow) < max(4., .01*min(size)):
            elbow = None
        rows.append(dict(wrist=wrist, elbow=elbow, dense=dense))
    if rows[0]["wrist"][0] >= rows[1]["wrist"][0]:
        raise ValueError("wrong ordinal mapping")
    a = all(r["elbow"] is not None for r in rows)
    f = all(len(r["dense"]) >= 5 for r in rows)
    for r in rows:
        if not a:
            r["elbow"] = None
        if not f:
            r["dense"] = []
    return rows, a, f, roots


def extract(folder, version, poses, labels, plan, archive, out):
    verify(folder, {"seal.json": SEALS[version]})
    links = checked(folder, "links.jsonl", "seal.json")
    assert len(links) == {"main": 2882, "offset": 2881}[version]
    used, stats = scope(plan, archive, {t["name"] for t in links})
    persons = defaultdict(list)
    for t in links:
        persons[t["pose"]].append(t)
    dual = {i for i, ts in persons.items() if len(ts) == 2 and ts[0]["name"] != ts[1]["name"]
            and ts[0]["side"] != ts[1]["side"] and iou(ts[0]["obj"], ts[1]["obj"]) == 0}
    counts, roots = Counter(), Counter()
    with out.open("x") as f:
        for t in links:
            p = poses[t["pose"]]
            k, photo, size = labels[p["person"]]
            assert p["photo"] == photo and p["size"] == size and len(k) == 408
            arms, a, dense, checks = candidates(k, size, p["left"])
            assert [r["wrist"] for r in arms] == p["points"]
            roots.update(checks)
            x, y, u, v = p["box"]
            flags = dict(arm=a, fingers=dense, both=a and dense, familiar=t["name"] in used,
                         dual=p["person"] in dual)
            counts.update({key: int(val) for key, val in flags.items()})
            item = dict(arms=arms, obj=t["obj"], size=size, scale=math.hypot(u-x, v-y),
                        name=t["name"], photo=photo, person=p["person"], flags=flags,
                        side=t["side"], target=t["side"] ^ p["left"])
            print(json.dumps(item, sort_keys=True, allow_nan=False), file=f)
    return dict(interactions=len(links), people=len(persons), coverage=counts,
                root_checks_per_interaction=roots, mirror=stats)


def sources():
    p = Path(__file__)
    return {f.name: digest(f) for f in [p, PROTOCOL] + [p.with_name("mq"+k+".py") for k in
            ("8_data", "23_hands", "23_join", "23_transfer")]}


def run(old, halpe, plan, archive, new):
    if not __debug__:
        raise RuntimeError("use assertions")
    name = "halpe_train_v1.json"
    verify(halpe, {name: PINS[name]})
    raw = json.loads((halpe/name).read_bytes())
    images = {r["id"]: (r["file_name"], [r["width"], r["height"]]) for r in raw["images"]}
    labels = {r["id"]: (r["keypoints"], *images[r["image_id"]]) for r in raw["annotations"]}
    assert len(labels) == 41712
    new.mkdir(parents=True, exist_ok=False)
    poses = {r["person"]: r for r in checked(old/"main", "people.jsonl", "seal.json")}
    assert len(poses) == len(labels)
    results = {}
    for v in SEALS:
        results[v] = extract(old/v, v, poses, labels, plan, archive, new/(v+".jsonl"))
        print(v, results[v], flush=True)
    dump(new/"coverage.json", dict(**results, seals=SEALS, halpe=PINS[name], code=sources()))
    dump(new/"seal.json", dict(files={n: digest(new/n) for n in
                                      ("coverage.json", "main.jsonl", "offset.jsonl")}))


def load(folder, v):
    info = json.loads((folder/"seal.json").read_bytes())
    verify(folder, info["files"])
    meta = json.loads((folder/"coverage.json").read_bytes())
    if meta["code"] != sources() or meta["seals"] != SEALS:
        raise ValueError("unrecognized feature inputs")
    return checked(folder, v+".jsonl", "seal.json")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("old", "halpe", "plan", "archive", "new"):
        cli.add_argument(key, type=Path)
    run(**vars(cli.parse_args()))
