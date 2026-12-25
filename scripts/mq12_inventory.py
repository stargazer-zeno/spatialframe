"""Inventory original MindCube training questions with paired viewpoint and side.

Run mq12_inventory.py DATA_DIR NEW_JSON. DATA_DIR has raw/MindCube_train.jsonl
and other_all_image/. Read training rows only. Do not create labels or images.
"""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import re

PATTERN = re.compile(
    r"From the viewpoint presented in image ([1-4]), what is to the (left|right) of the (.+?)\?$")
CHOICES = re.compile(r"^A\. (.+?) B\. (.+?) C\. (.+?) D\. (.+)$")


def parse(row):
    if not row["id"].startswith("among_") or len(row["images"]) != 4:
        return None
    stem, sep, options = row["question"].partition("? ")
    if not sep:
        return None
    phrase = PATTERN.search(stem+"?")
    if not phrase:
        return None
    m = CHOICES.fullmatch(options.strip())
    assert m and row["gt_answer"] in list("ABCD")
    choices = [" ".join(s.casefold().split()) for s in m.groups()]
    view, side, obj = phrase.groups()
    # Hold the prompt prefix, anchor, ordered images and unordered option texts fixed.
    group = (tuple(row["images"]), stem[:phrase.start()], obj, tuple(sorted(choices)))
    answer = choices["ABCD".index(row["gt_answer"])]
    return group, int(view), side, answer


def inventory(root):
    path = root/"raw/MindCube_train.jsonl"
    data = path.read_bytes()
    groups = defaultdict(dict)
    ids, dirs, images = set(), set(), set()
    excluded = Counter()
    for line in data.splitlines():
        row = json.loads(line)
        assert row["id"] not in ids
        ids.add(row["id"])
        result = parse(row)
        if result is None:
            continue
        key, view, side, answer = result
        if len(set(key[-1])) != 4:
            excluded["nonunique_options"] += 1
            continue
        assert (view, side) not in groups[key]
        groups[key][view, side] = answer
        images.update(key[0])
        dirs.add(tuple(sorted({str(Path(f).parent) for f in key[0]})))
    counts = Counter()
    complete_dirs, complete_images = set(), set()
    for (files, _, _, _), table in groups.items():
        full = [v for v in range(1,5) if all((v,s) in table for s in ("left","right"))]
        counts["rows"] += len(table)
        counts["groups"] += 1
        counts["complete_views"] += len(full)
        if len(full) < 2:
            continue
        counts["groups_two_or_more_views"] += 1
        counts["groups_all_four_views"] += len(full) == 4
        counts["usable_original_rows"] += 2*len(full)
        complete_dirs.add(tuple(sorted({str(Path(f).parent) for f in files})))
        complete_images.update(files)
        # Count overlapping rectangles, not independent scenes.
        for v,w in combinations(full,2):
            a,b,c,d = (table[j,s] for j in (v,w) for s in ("left","right"))
            counts["rectangles"] += 1
            counts["side_changes"] += int(a != b) + int(c != d)
            counts["view_changes"] += int(a != c) + int(b != d)
            counts["double_preserves"] += int(a == d) + int(b == c)
            counts["crossed"] += a == d and b == c and a != b
    from PIL import Image
    valid = 0
    for f in sorted(complete_images):
        assert not Path(f).is_absolute() and ".." not in Path(f).parts
        if (root/f).is_file():
            with Image.open(root/f) as im:
                im.verify()
            valid += 1
    return dict(rows_scanned=len(ids), train_sha256=sha256(data).hexdigest(),
                matched_image_paths=len(images), matched_directories=len(dirs),
                complete_directories=len(complete_dirs), complete_image_paths=len(complete_images),
                verified_images=valid, excluded=dict(excluded), counts=dict(counts))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    result = inventory(args.root)
    with args.out.open("x") as f:
        print(json.dumps(result, indent=2, sort_keys=True), file=f)
    print(result)
