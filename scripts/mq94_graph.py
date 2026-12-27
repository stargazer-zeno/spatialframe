"""Prepare local GQA train box diagnostics from an official HTTPS stream.

python -BI scripts/mq94_graph.py NEW_DIR
The only outputs are doubled box centers and canvas sizes, validity and name multiplicity
flags (local), plus an aggregate receipt. No relations or names are retained.
"""
import gzip
import json
import sys
from collections import Counter
from pathlib import Path
if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from mq94_stream import digest, member, records, require


def project(scene):
    w, h = scene["width"], scene["height"]
    require(w > 0 and h > 0, "canvas")
    objects = scene["objects"]
    names = Counter(v["name"].strip().lower() for v in objects.values())
    out = {}
    for k, obj in objects.items():
        x, y, a, b = (obj[f] for f in ("x", "y", "w", "h"))
        valid = 0 <= x < x+a <= w and 0 <= y < y+b <= h
        unique = names[obj["name"].strip().lower()] == 1
        out[k] = [2*x+a, 2*y+b, int(valid), int(unique)]
    return w*2, h*2, out


def run(out):
    out.mkdir()
    meta, seen, total = {}, set(), 0
    target = out/"centers.jsonl.gz"
    with gzip.open(target, "xt", compresslevel=2) as g:
        for im, obj in records(member(10, meta)):
            require(im not in seen, "duplicate image")
            seen.add(im)
            row = project(obj)
            total += len(row[2])
            print(json.dumps([im, *row], separators=(",", ":")), file=g)
    meta.update(images=len(seen), objects=total, local=digest(target))
    (out/"graph.json").write_text(json.dumps(meta, indent=2)+"\n")
    print(out.resolve(), meta)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
