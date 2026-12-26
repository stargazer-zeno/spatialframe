"""Conditional person retrieval on existing HAKE and Halpe train annotations.

Used by mq32_audit. Only the scoring layer sees the matched interaction owner.
"""
from collections import Counter, defaultdict
from itertools import combinations
import json
import tarfile

from mq8_data import digest
from mq16_fit import require
from mq23_join import PINS, MEMBER, match, training, valid
from mq31_audit import interval
from mq32_subject import POLICIES, OBJECTS, intersect, rank

BOARDS = {"skateboard", "surfboard", "snowboard"}


def family(noun, verb):
    if noun in BOARDS and verb in ("stand_on", "ride"):
        return "board"
    if noun != "person" and verb in ("hold", "carry"):
        return "held"


def load_data(hake, halpe):
    for f in ("halpe_train_v1.json", "hico_hoi_list.txt", "hico-det-instance-level.tar.gz"):
        require(digest((halpe if f.startswith("halpe") else hake)/f) == PINS[f], "source changed")
    data = json.loads((halpe/"halpe_train_v1.json").read_bytes())
    images = {x["id"]: x for x in data["images"]}
    people = defaultdict(list)
    for a in data["annotations"]:
        im = images[a["image_id"]]
        require(im["source"] == "hico" and not a["iscrowd"], "source")
        name = training(im["file_name"])
        size = im["width"], im["height"]
        x, y, w, h = a["bbox"]
        b = (x, y, x+w, y+h)
        if valid(b, *size):
            people[name, size].append(dict(box=b, size=size))
    hoi = {int(k): (n, v) for k, n, v in
           (line.split() for line in (hake/"hico_hoi_list.txt").read_text().splitlines() if line.strip())}
    require(set(hoi) == set(range(1, 601)), "hoi vocabulary")
    with tarfile.open(hake/"hico-det-instance-level.tar.gz") as archive:
        interactions = json.load(archive.extractfile(MEMBER))
    require(sum(len(v["labels"]) for v in interactions.values()) == 117654, "interaction count")
    return people, hoi, interactions


def examples(data, offset, flow):
    people, hoi, interactions = data
    for name, im in interactions.items():
        training(name)
        require(im["path_prefix"].endswith("/train2015") and im["dataset"] == "hico-det", "split")
        groups = defaultdict(set)
        for row in im["labels"]:
            noun, verb = hoi[row["hoi_id"]]
            kind = family(noun, verb)
            if not kind:
                continue
            flow[kind]["labels"] += 1
            size = row["width"], row["height"]
            def convert(b):
                x, y, u, v = b
                return x-offset, y-offset, u, v
            obj = convert(row["object_bbox"])
            owner = convert(row["human_bbox"])
            groups[kind, noun, size, obj].add(owner)
        for (kind, noun, size, obj), owners in groups.items():
            c = flow[kind]
            c["unique"] += 1
            if len(owners) != 1:
                c["shared"] += 1
                continue
            target, = owners
            if not valid(target, *size) or not valid(obj, *size):
                c["invalid"] += 1
                continue
            candidates = people.get((name, size), [])
            if len(candidates) < 2:
                c["few"] += 1
                continue
            ref = match(target, size, candidates)
            if isinstance(ref, str):
                c[ref] += 1
                continue
            c["usable"] += 1
            yield kind, noun, name, size, obj, sorted(p["box"] for p in candidates), ref["box"]


def predict(people, size, obj):
    return {k: rank(people, size, k, obj if k in ("nearest", "overlap") else None)
            for k in POLICIES}


def first_pair(rows):
    for a, b in combinations(sorted(rows, key=lambda row: row[0]), 2):
        if not intersect(a[0], b[0]) and a[1] != b[1]:
            return a, b


def summarize(rows):
    c = Counter()
    group = defaultdict(list)
    bins = {k: defaultdict(list) for k in POLICIES if k != "nearest"}
    nouns = Counter()
    for noun, name, size, obj, answer, preds in rows:
        nouns[noun] += 1
        group[name, size, noun].append((obj, answer, preds))
        hits = {k: b == answer for k, b in preds.items()}
        for k in POLICIES:
            c[k] += int(hits[k])
            c[k+"_ties"] += int(preds[k] is None)
            if k != "nearest":
                diff = int(hits["nearest"])-int(hits[k])
                c["gain_vs_"+k] += int(diff == 1)
                c["loss_vs_"+k] += int(diff == -1)
                bins[k][name].append(diff)
    paired = Counter(n=0)
    for bucket in group.values():
        pair = first_pair(bucket)
        if not pair:
            continue
        paired["n"] += 1
        (_, x, s), (_, y, t) = pair
        for k in POLICIES:
            paired[k+"_both"] += int(s[k] == x and t[k] == y)
            paired[k+"_changed"] += int(s[k] is not None and t[k] is not None and s[k] != t[k])
    return dict(n=len(rows), hits=c, pairs=paired, nouns=nouns,
                nearest_minus={k: interval(v) for k, v in bins.items()})


def evaluate(data, offset):
    flow = {"board": Counter(), "held": Counter()}
    cohorts = {"board": [], "held": [], "related": []}
    for kind, noun, name, size, obj, people, answer in examples(data, offset, flow):
        preds = predict(people, size, obj)
        require(preds == predict(people[::-1], size, obj), "candidate ordering")
        row = (noun, name, size, obj, answer, preds)
        cohorts[kind].append(row)
        if kind == "held" and noun in set(OBJECTS.values())-{"bag"}:
            cohorts["related"].append(row)
    results = {k: summarize(v) for k, v in cohorts.items()}
    passed = all(results[k]["n"] and results[k]["nearest_minus"][m]["ci95"][0] > 0
                 for k in ("held", "board") for m in ("largest", "central"))
    return dict(flow=flow, results=results, supported=passed)
