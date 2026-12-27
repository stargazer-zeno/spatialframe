"""Execute train programs after mq97_blind, called by mq97_prefetch.

Keep ordinal relations, compact attributes, program resolutions and text
digests in private storage. No raw question text or answer field is saved.
"""
from collections import Counter
import gzip
from itertools import zip_longest
import json
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from mq97_input import PLAN, digest, program, record, require, steps, write

ATTRS = ("shape", "size", "color", "material")
OPP = {"left": "right", "right": "left", "front": "behind", "behind": "front"}


def scene(item):
    attrs = [tuple(sys.intern(o[k]) for k in ATTRS) for o in item["objects"]]
    valid = set(range(len(attrs)))
    edges = {d: [tuple(v) for v in seq] for d, seq in item["relationships"].items()}
    require(edges.keys() == OPP.keys(), "directions")
    for d, seq in edges.items():
        require(len(seq) == len(attrs), "missing relation")
        for i, v in enumerate(seq):
            require(set(v) <= valid-{i} and len(set(v)) == len(v) and
                    not set(v).intersection(edges[OPP[d]][i]) and
                    all(i in edges[OPP[d]][a] for a in v), "inconsistent relation")
    return attrs, edges


def execute(ops, attrs, edges):
    values = []
    for op, args, label in ops:
        xs = [values[i] for i in args]
        if op == "scene":
            v = set(range(len(attrs)))
        elif op.startswith("filter_"):
            col = ATTRS.index(op[7:])
            v = {i for i in xs[0] if attrs[i][col] == label}
        elif op == "unique":
            require(len(xs[0]) == 1, "not unique")
            v = next(iter(xs[0]))
        elif op == "relate":
            v = set(edges[label][xs[0]])
        elif op.startswith("query_"):
            v = attrs[xs[0]][ATTRS.index(op[6:])]
        elif op.startswith("same_"):
            col = ATTRS.index(op[5:])
            a = xs[0]
            v = {i for i, x in enumerate(attrs) if i != a and x[col] == attrs[a][col]}
        elif op.startswith("equal_"):
            v = xs[0] == xs[1]
        elif op == "intersect":
            v = xs[0] & xs[1]
        elif op == "union":
            v = xs[0] | xs[1]
        elif op == "count":
            v = len(xs[0])
        elif op == "exist":
            v = bool(xs[0])
        elif op == "greater_than":
            v = xs[0] > xs[1]
        elif op == "less_than":
            v = xs[0] < xs[1]
        else:
            raise ValueError("unhandled operation "+op)
        values.append(v)
    return values


def answer(v):
    return ("yes" if v else "no") if isinstance(v, bool) else str(v)


def events(ops, values):
    direct, final = steps(ops)
    used = sorted({values[i] for i, (op, _, _) in enumerate(ops) if op == "unique"})
    results = []
    for i, j in direct:
        filters = []
        k = ops[j][1][0]
        while k != i:
            op, args, label = ops[k]
            filters.append((ATTRS.index(op[7:]), label))
            k = args[0]
        anchor = values[ops[i][1][0]]
        require(anchor in used and anchor != values[j], "anchor")
        results.append([values[j], anchor, ops[i][2], filters,
                        ATTRS.index(ops[-1][0][6:]) if j == final else None])
    return used, results


def code():
    return {f: digest(Path(__file__).with_name(f)) for f in ("mq97_trace.py", "mq97_prefetch.py")}


def trace(blind, out, support, source):
    out.mkdir()
    meta, counts = {}, Counter()
    scenes = {}
    with gzip.open(out/"scenes.gz", "xt", compresslevel=2) as f:
        for obj in source("scenes", meta.setdefault("scenes", {})):
            im = obj["image_index"]
            require(im not in scenes, "duplicate scene")
            scenes[im] = scene(obj)
            counts["instances"] += len(scenes[im][0])
            print(json.dumps([im, *scenes[im]], separators=(",", ":")), file=f)
    counts["scenes"] = len(scenes)
    require(len(scenes) == 70000, "scene count")
    print("verified scenes", len(scenes), flush=True)
    with gzip.open(out/"steps.gz", "xt", compresslevel=2) as f, gzip.open(blind/"frame.gz", "rt") as b:
        for q, ref in zip_longest(source("questions", meta.setdefault("questions", {})), b):
            require(q is not None and ref is not None, "unaligned")
            ops = program(q)
            row = record(q, ops)
            require(row == json.loads(ref), "changed train question")
            im, idx, key, rel, n, main = row
            values = execute(ops, *scenes[im])
            counts["questions"] += 1
            counts["spatial"] += rel
            counts["match"] += int(answer(values[-1]) == q["answer"])
            counts["main"] += main
            counts["steps"] += n
            if n:
                used, ev = events(ops, values)
                require(sum(x[-1] is not None for x in ev) == main, "main question")
                print(json.dumps([im, idx, key, used, ev], separators=(",", ":")), file=f)
    print(dict(counts), flush=True)
    require(meta["questions"] == support["questions"], "source changed")
    require(counts["match"] == counts["questions"] == 699989, "answer mismatch")
    write(out/"replay.json", dict(counts=dict(counts), protocol=PLAN, sources=meta))
    write(out/"seal.json", dict(blind=digest(blind/"seal.json"), code=code(),
                                files={f: digest(out/f) for f in ("replay.json", "scenes.gz", "steps.gz")}))
    print("sealed", digest(out/"seal.json"), out.resolve())


def verify(blind, root):
    s = json.loads((root/"seal.json").read_bytes())
    require(s["code"] == code() and s["blind"] == digest(blind/"seal.json") and
            all(digest(root/f) == h for f, h in s["files"].items()), "trace seal")
    return json.loads((root/"replay.json").read_bytes())["counts"]
