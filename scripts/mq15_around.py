"""Freeze native MindCube Around turn pairs with independent answer records.

Run mq15_around.py DATA NEW_PLAN --split dev|hold. DATA contains the original
raw/MindCube_train.jsonl and images. Supply only public.jsonl and its seal to
inference. Grouping, folder assignment and borrowed frames use no answers.
"""
import argparse
from collections import defaultdict
from hashlib import sha256
import io
import json
from pathlib import Path
import re

from mq8_data import digest, dump
from mq13_data import CHOICES, TRAIN, write_rows
from mq14_data import answers, require


SEED = 20261226
CUT = 18
VIEWS = ("front", "back")
TURNS = ("left", "right")
QUESTION = re.compile(
    r"Based on these three images \(image 1, 2, and 3\) showing the same scene "
    r"from different viewpoints \((front|back), left, and right\): "
    r"If I am standing at the same spot and facing the same direction as shown "
    r"in image ([23]), then I turn (left|right) and go straight, (.+)\?")


def fingerprint(item):
    data = json.dumps([SEED, item], ensure_ascii=True, separators=(",", ":"))
    return sha256(data.encode()).hexdigest()


def parse(rid, question):
    stem, sep, text = question.partition("? ")
    match = QUESTION.fullmatch(stem + "?")
    choices = CHOICES.fullmatch(text)
    require(sep and match and choices, "Unrecognized Around question or options")
    head, slot, turn, tail = match.groups()
    options = choices.groups()
    require(len(set(options)) == 4, "Duplicate options")
    return head, (int(slot)-1, turn), (rid, stem+"?", options)


def inventory(source):
    require(digest(source) == TRAIN, "Training source mismatch")
    all_rows = defaultdict(list)
    with source.open("rb") as stream:
        for line in stream:
            r = json.loads(line)
            rid = r["id"]
            if rid.startswith("aroundnew_") and "_q3_" in rid:
                all_rows[tuple(r["images"])].append((rid, r["question"].strip()))
    require(len(all_rows) == 159, "Around inventory changed")
    folders = defaultdict(dict)
    for paths, rows in all_rows.items():
        if len(rows) != 4:
            continue
        directory = str(Path(paths[0]).parent)
        require(len(paths) == len(set(paths)) == 3 and
                all(str(Path(p).parent) == directory for p in paths), "Invalid triplet")
        table = {}
        heads = set()
        for rid, q in rows:
            head, cell, entry = parse(rid, q)
            require(cell not in table, "Duplicate query and turn")
            table[cell] = entry
            heads.add(head)
        require(len(heads) == 1 and head not in folders[directory], "Ambiguous camera prefix")
        for v in (1, 2):
            _, left, a = table[v, "left"]
            _, right, b = table[v, "right"]
            require(left.replace("then I turn left", "then I turn right", 1) == right
                    and set(a) == set(b), "Not a natural turn pair")
        folders[directory][head] = paths, table
    require(len(folders) == 27 and all(set(v) == set(VIEWS) for v in folders.values()),
            "Expected two triplets for each of 27 directories")
    return folders


def image_index(data, folders):
    """Allow shared views within one folder, reject identical images in different folders."""
    from PIL import Image
    images, owners = {}, {}
    root = data.resolve()
    for folder, items in folders.items():
        for paths, _ in items.values():
            for rel in paths:
                if rel in images:
                    require(images[rel]["folder"] == folder, "Image path shared across folders")
                    continue
                path = data/rel
                require(not Path(rel).is_absolute() and ".." not in Path(rel).parts and
                        path.resolve().is_relative_to(root), "Unsafe image path")
                blob = path.read_bytes()
                with Image.open(io.BytesIO(blob)) as src:
                    pic = src.convert("RGB")
                    rgb = sha256(pic.tobytes()).hexdigest()
                    shape = pic.size
                h = sha256(blob).hexdigest()
                for signature in (("bytes", h), ("rgb", rgb)):
                    require(owners.setdefault(signature, folder) == folder,
                            "Image bytes or RGB shared across directories")
                images[rel] = dict(path=rel, sha=h, rgb=rgb, size=shape, folder=folder)
            require(len({images[p]["rgb"] for p in paths}) == 3, "Repeated frame in triplet")
    return images


def donors(selected, folders, images):
    # Preserve every visual tensor shape and the physical camera list.
    bins = defaultdict(list)
    for i, d in enumerate(selected):
        signature = tuple(images[p]["size"] for head in VIEWS for p in folders[d][head][0])
        bins[signature].append(i)
    result = {}
    for members in bins.values():
        require(len(members) > 1, "No same-resolution donor")
        result.update(zip(members, members[1:]+members[:1]))
    return [result[i] for i in range(len(selected))]


def build(folders, images, split):
    require(split in ("dev", "hold"), "Invalid split")
    ordered = sorted(folders, key=fingerprint)
    start, stop = (0, CUT) if split == "dev" else (CUT, len(ordered))
    selected = ordered[start:stop]
    peers = donors(selected, folders, images)
    public, records = [], []
    for i, directory in enumerate(selected):
        for j, head in enumerate(VIEWS):
            paths, table = folders[directory][head]
            frames = [dict(path=p, sha=images[p]["sha"]) for p in paths]
            donor = 8*peers[i] + 4*j
            for query in (1, 2):
                pair = 4*(start+i) + 2*j + query-1
                for turn in TURNS:
                    rid, question, options = table[query, turn]
                    public.append(dict(question=question, options=list(options), frames=frames,
                                       query=query, donor=donor))
                    records.append(dict(source=directory, pair=pair, id=rid, turn=turn))
    require(len(set(r["id"] for r in records)) == len(records) == 8*len(selected),
            "Duplicate or missing native question")
    summary = dict(seed=SEED, split=split, cut=CUT, ordered_folders=list(map(fingerprint, ordered)),
                   selected=list(map(fingerprint, selected)), donor_folders=peers,
                   train=TRAIN, selected_ids=[r["id"] for r in records],
                   unique_paths=len(images), unique_files=len({v["sha"] for v in images.values()}),
                   unique_rgb=len({v["rgb"] for v in images.values()}),
                   repeated_across_folders=0,
                   frames=[images[p] for p in sorted(images)])
    return public, records, summary


def prepare(data, plan, split):
    if plan.exists():
        raise FileExistsError(plan)
    source = data/"raw/MindCube_train.jsonl"
    folders = inventory(source)
    public, rows, summary = build(folders, image_index(data, folders), split)
    gold = answers(source, {r["id"] for r in rows})
    labels = [dict(r, gold=gold[r["id"]]) for r in rows]
    plan.mkdir()
    write_rows(plan/"public.jsonl", public)
    write_rows(plan/"labels.jsonl", labels)
    dump(plan/"split.json", summary)
    files = {"public.jsonl": digest(plan/"public.jsonl")}
    common = dict(n=len(public), seed=SEED, code=digest(Path(__file__)), split=split, train=TRAIN)
    dump(plan/"public.seal.json", dict(common, files=files))
    for name in ("public.seal.json", "labels.jsonl", "split.json"):
        files[name] = digest(plan/name)
    dump(plan/"labels.seal.json", dict(common, files=files))
    print(split, len(summary["selected"]), "directories", len(public)//2, "pairs",
          len(public), "questions", files["public.jsonl"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("plan", type=Path)
    parser.add_argument("--split", choices=("dev", "hold"), required=True)
    args = parser.parse_args()
    prepare(args.data, args.plan, args.split)
