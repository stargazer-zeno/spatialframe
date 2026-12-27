"""Join official training instances only after verifying the blind projection."""
from collections import Counter, defaultdict
import gzip
import json
import math
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from mq96_input import REFS, INST, PLAN, REV, blind_rows, fetch, digest, require, write, held
import mq96_blind as blind


def values(x):
    return list(map(int, x if isinstance(x, list) else [x]))


def annotation(ref, cats, count):
    ids = values(ref["ann_id"])
    y = set(ids) - {-1}
    count["mixed"] += int(-1 in ids and bool(y))
    count["duplicate"] += int(len(ids) != len(set(ids)))
    count["negative_other"] += int(any(a < 0 for a in y))
    count["no_target_sentinel"] += int(ids == [-1])
    count["empty_list"] += int(not ids)
    if "no_target" in ref:
        count["flag_disagreement"] += int(bool(ref["no_target"]) != (not y))
    else:
        count["flag_absent"] += 1
    count["outside_image"] += len(y - cats.keys())
    if y and y <= cats.keys():
        count["category_disagreement"] += int({cats[a] for a in y} != set(values(ref["category_id"])))
    return tuple(sorted(y))


def build(data, src, raw):
    scenes = {im: {} for im in data}
    labels = {im: [] for im in data}
    names = {c["id"]: c["name"] for c in raw["categories"]}
    c, seen = Counter(), set()
    for a in raw["annotations"]:
        im = a["image_id"]
        if im not in scenes:
            continue
        k = a["id"]
        require(k >= 0 and k not in seen and a["category_id"] in names, "invalid instance")
        seen.add(k)
        b = a["bbox"]
        require(len(b) == 4 and all(map(math.isfinite, b)), "invalid bbox")
        c["nonpositive_boxes"] += int(min(b[2:]) <= 0)
        scenes[im][k] = [k, a["category_id"], *b]
    rids = set()
    for r in src:
        if r["split"] != "train":
            continue
        im = r["image_id"]
        rid = (im, r["ref_id"])
        c["duplicate_ref"] += int(rid in rids)
        rids.add(rid)
        y = annotation(r, {k: a[1] for k, a in scenes[im].items()}, c)
        labels[im].extend([y]*len(r["sentences"]))
        c["references"] += 1
    result = {}
    for h in (False, True):
        n = Counter()
        for im, rows in data.items():
            if held(im) != h:
                continue
            require(len(rows) == len(labels[im]), "alignment")
            bytext = defaultdict(set)
            for row, y in zip(rows, labels[im]):
                bytext[row[2]].add(y)
                n["rows_"+str(min(len(y), 3))] += 1
            n["images"] += 1
            n["instances"] += len(scenes[im])
            n["no_boxes"] += int(not scenes[im])
            n["unique_image_texts"] += len(bytext)
            n["ambiguous_image_texts"] += sum(len(u) > 1 for u in bytext.values())
            n["ambiguous_rows"] += sum(len(bytext[r[2]]) > 1 for r in rows)
            n["ambiguous_images"] += int(any(len(u) > 1 for u in bytext.values()))
        result["hold" if h else "fit"] = dict(n)
    result.update(protocol=PLAN, revision=REV, integrity=dict(c))
    return result, scenes, labels, names


def load(root, blind_root, data):
    seal = json.loads((root/"seal.json").read_bytes())
    p = root/"targets.jsonl.gz"
    require(seal["blind"] == digest(blind_root/"seal.json") and seal["data"] == digest(p) and
            seal["code"] == digest(Path(__file__)) and seal["audit"] == digest(root/"audit.json"), "seal")
    with gzip.open(p, "rt") as f:
        names = {int(k): v for k, v in json.loads(next(f)).items()}
        scenes = {im: (boxes, list(map(frozenset, ys))) for im, boxes, ys in map(json.loads, f)}
    require(data.keys() == scenes.keys() and all(len(data[i]) == len(scenes[i][1]) for i in data), "rows")
    return names, scenes


def run(b, out):
    require(not out.exists(), "new directory required")
    data = blind.load(b)
    src = fetch(REFS)
    require(blind_rows(src) == data, "rejoin mismatch")
    audit, scenes, labels, names = build(data, src, fetch(INST))
    print(json.dumps(audit, sort_keys=True), flush=True)
    out.mkdir()
    write(out/"audit.json", audit)
    for k in ("mixed", "negative_other", "outside_image", "flag_disagreement", "duplicate_ref"):
        require(not audit["integrity"].get(k, 0), "unresolved "+k)
    p = out/"targets.jsonl.gz"
    with gzip.open(p, "xt", compresslevel=2) as f:
        print(json.dumps(names, sort_keys=True), file=f)
        for im in sorted(data):
            print(json.dumps([im, sorted(scenes[im].values()), labels[im]], separators=(",", ":")), file=f)
    write(out/"seal.json", dict(blind=digest(b/"seal.json"), data=digest(p),
                                 code=digest(Path(__file__)), audit=digest(out/"audit.json")))


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
