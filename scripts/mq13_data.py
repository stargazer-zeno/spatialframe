"""Freeze MindCube training prompts without answers and seal labels separately.

From repo root run mq13_data.py DATA PLAN. DATA contains raw/MindCube_train.jsonl.
PLAN must not exist. Inference reads only public.jsonl and training images.
"""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import re

from mq8_data import digest, dump
from mq12_inventory import CHOICES, PATTERN

TRAIN = "d0ee3f89d5c1b0aae5c04b0939cda36981b221dc0dca670c908dc2186edb6361"
SEED = 20261225
LETTERS = "ABCD"
CELLS = [(v,s) for v in range(1,5) for s in ("left","right")]
MODES = ("full","wrong","text","options","roll","swap")
VIEWS = ("front","left","back","right")
ORDER = "(front, left, back, and right)"
SUFFIX = "\nAnswer with the option letter only."


def fingerprint(obj):
    return sha256(json.dumps([SEED, obj], ensure_ascii=True, separators=(",",":")).encode()).hexdigest()


def normal(x):
    return " ".join(x.casefold().split())


def parse_input(r):
    """Parse only the original question, relative paths and id."""
    if not r["id"].startswith("among_") or len(r["images"]) != 4:
        return None
    stem, sep, opts = r["question"].partition("? ")
    phrase = PATTERN.search(stem+"?") if sep else None
    if not phrase:
        return None
    choices = CHOICES.fullmatch(opts.strip()).groups()
    words = tuple(sorted(map(normal, choices)))
    if len(set(words)) != 4:
        return None
    v, side, obj = phrase.groups()
    key = (tuple(r["images"]), stem[:phrase.start()], obj, words)
    return key, (int(v), side), choices


def clusters(groups):
    """Connected components of overlapping option sets, not measured room identities."""
    words = sorted({key[3] for key in groups})
    root = {w:w for w in words}
    for x,y in combinations(words, 2):
        if len(set(x) & set(y)) >= 3:
            a,b = root[x], root[y]
            root = {w:(a if z == b else z) for w,z in root.items()}
    out = defaultdict(list)
    for k in groups:
        out[root[k[3]]].append(k)
    return [sorted(v, key=fingerprint) for v in out.values()]


def choose(groups):
    parts = sorted(clusters(groups), key=fingerprint)
    used, split = [], []
    for part in parts:
        first = part[0]
        other = next((k for k in part if normal(k[2]) != normal(first[2])
                      and Path(k[0][0]).parent != Path(first[0][0]).parent), None)
        picked = other is not None and len(used) < 32
        split.append(dict(cluster=fingerprint(part), exposed=picked,
                          members=[fingerprint(k) for k in part]))
        if picked:
            used.extend([first,other])
    assert len(used) == 32 and len({Path(k[0][0]).parent for k in used}) == 32
    return used, split


def donors(selected):
    """Try cyclic permutations of whole clusters, preserving each image set once."""
    n = len(selected)
    def cost(d):
        return sum(len(set(x[3]) & set(selected[(i+d)%n][3])) for i,x in enumerate(selected))
    shift = min(range(2,n,2), key=cost)
    return [(i+shift)%n for i in range(n)]


def transform(stem, choices, mode, permutation):
    assert stem.count(ORDER) == 1 and mode in MODES
    if mode == "roll":
        choices = choices[1:] + choices[:1]
    if mode == "swap":
        a,b,c,d = (VIEWS[i] for i in permutation)
        stem = stem.replace(ORDER, f"({a}, {b}, {c}, and {d})")
    options = " ".join(f"{l}. {q}" for l,q in zip(LETTERS,choices))
    return (options if mode == "options" else stem+" "+options)+SUFFIX


def write_rows(path, rows):
    with path.open("x") as f:
        for x in rows:
            print(json.dumps(x, sort_keys=True), file=f)


def prepare(data, plan):
    from PIL import Image
    source = data/"raw/MindCube_train.jsonl"
    assert digest(source) == TRAIN
    groups, rows = defaultdict(dict), {}
    for line in source.read_bytes().splitlines():
        r = json.loads(line)
        parsed = parse_input({k:r[k] for k in ("id","images","question")})
        if parsed is None:
            continue
        key, cell, choices = parsed
        assert cell not in groups[key] and r["id"] not in rows
        groups[key][cell] = r["id"], choices
        rows[r["id"]] = r
    complete = {k:t for k,t in groups.items() if set(t) == set(CELLS)}
    assert len(complete) == 231
    selected, split = choose(complete)
    wrong = donors(selected)
    images, pixels = {}, set()
    for key in selected:
        for f in key[0]:
            assert f not in images and not Path(f).is_absolute() and ".." not in Path(f).parts
            with Image.open(data/f) as im:
                pic = im.convert("RGB")
                h = sha256(pic.tobytes()).hexdigest()
                assert h not in pixels
                pixels.add(h)
                images[f] = dict(path=f, sha=digest(data/f), rgb=h, size=pic.size)
    assert len(pixels) == 128
    public, labels = [], []
    for i,key in enumerate(selected):
        perm = (0,3,2,1) if i%2 == 0 else (2,1,0,3)
        assert i//2 != wrong[i]//2
        table = complete[key]
        for mode in MODES:
            files = selected[wrong[i]][0] if mode == "wrong" else key[0]
            if mode == "swap":
                files = tuple(files[j] for j in perm)
            if mode in ("text","options"):
                files = ()
            for v,s in CELLS:
                rid, opts = table[v,s]
                question = rows[rid]["question"]
                prompt = transform(question.partition("? ")[0]+"?", opts, mode, perm)
                if mode in ("full", "text", "wrong"):
                    assert prompt == question.strip()+SUFFIX
                public.append(dict(paths=[images[f] for f in files], prompt=prompt))
                source_view = perm[v-1]+1 if mode == "swap" else v
                origin, options = table[source_view,s]
                gold = normal(options[LETTERS.index(rows[origin]["gt_answer"])])
                ordering = opts[1:]+opts[:1] if mode == "roll" else opts
                # Integer labels are local indices in the sorted set of object texts.
                codes = [key[3].index(normal(o)) for o in ordering]
                labels.append(dict(group=i, cluster=i//2, mode=mode, view=v, side=s,
                                   source_view=source_view, ordered=codes, gold=key[3].index(gold),
                                   original=rid, source=origin))
    assert len(public) == len(labels) == 1536
    plan.mkdir()
    dump(plan/"split.json", dict(clusters=split, selected=[fingerprint(k) for k in selected],
         donors=wrong, shared_words=[len(set(k[3]) & set(selected[j][3])) for k,j in zip(selected,wrong)]))
    for name, records in (("public",public), ("labels",labels)):
        file = name+".jsonl"
        write_rows(plan/file, records)
        names = [file] + (["split.json"] if name == "labels" else [])
        dump(plan/(name+".seal.json"), dict(n=len(records), train=TRAIN, seed=SEED,
             code=digest(Path(__file__)), files={k:digest(plan/k) for k in names}))
    print("clusters", len(split), "active", sum(s["exposed"] for s in split),
          "groups", len(selected), "images", len(pixels), "contexts", len(public))
    print("input sizes", Counter(tuple(x["size"]) for x in images.values()).most_common(6))
    print("public", digest(plan/"public.jsonl"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("plan", type=Path)
    a = p.parse_args()
    prepare(a.data, a.plan)
