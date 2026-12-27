"""Supplementary real-photo ceilings on SpatialSense train annotations.

python -BI scripts/mq97_sense.py OUTPUT.json
No raw records saved. Compare official polarities after fixing box groups.
"""
from collections import Counter, defaultdict
import hashlib
from itertools import combinations
import json
from pathlib import Path
import sys
import time
import urllib.request
if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from mq97_input import ROOT, digest, require, write

EXT = "5b3f40995cad6b5db755d0fa7cbbd03a60cf90e9423afb75981521b3637b5728"
SS = "ae8f613ff1886e27e06f154cc01393c8a86025ae7f8f3664a7fd2308d771bf39"
URL = "https://zenodo.org/records/8104370/files/annotations.json"
GROUPS = ("name", "overlap", "exact", "distinct")


def load():
    for i in range(3):
        try:
            with urllib.request.urlopen(URL, timeout=60) as r:
                data = r.read(5954905)
            require(hashlib.sha256(data).hexdigest() == SS, "checksum")
            return json.loads(data)
        except OSError:
            if i == 2:
                raise
            time.sleep(1+i)


def norm(s):
    return " ".join(s.lower().split())


def iou(a, b):
    def area(v):
        return max(0, v[1]-v[0])*max(0, v[3]-v[2])
    i = area([max(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), min(a[3], b[3])])
    u = area(a)+area(b)-i
    return i/u if u else 0.


def pairs(rows):
    groups = defaultdict(list)
    for i, ann in enumerate(rows):
        groups[norm(ann["predicate"]), norm(ann["subject"]["name"]), norm(ann["object"]["name"])].append(i)
    for ids in groups.values():
        for i, j in combinations(ids, 2):
            a, b = (rows[k]["subject"]["bbox"] for k in (i, j))
            if a == b:
                continue
            u, v = (rows[k]["object"]["bbox"] for k in (i, j))
            yield i, j, "name"
            if iou(u, v) >= .5:
                yield i, j, "overlap"
            if u == v:
                yield i, j, "exact"
                if iou(a, b) <= .5 and a != u and b != v:
                    yield i, j, "distinct"


def audit(records):
    counts = {k: Counter() for k in ("fit", "hold")}
    seen = set()
    for item in records:
        if item["split"] != "train":
            continue
        url = item["url"]
        h = hashlib.sha256(("ss97/"+url).encode()).digest()
        c = counts["hold" if int.from_bytes(h[:8], "big") % 10 >= 7 else "fit"]
        rows = item["annotations"]
        c["images"] += 1
        c["repeated_url"] += url in seen
        seen.add(url)
        c["annotations"] += len(rows)
        planned = list(pairs(rows))
        require(all(type(r["label"]) is bool for r in rows), "relation label")
        n = Counter()
        for i, j, group in planned:
            n[group] += 1
            n[group+"_opposite"] += rows[i]["label"] != rows[j]["label"]
        for group in GROUPS:
            for suffix in ("", "_opposite"):
                k = group+suffix
                c[k+"_pairs"] += n[k]
                c[k+"_images"] += n[k] > 0
    return {k: dict(v) for k, v in counts.items()}


def run(out):
    require(digest(ROOT/"extension.md") == EXT and not out.exists(), "preflight")
    result = audit(load())
    write(out, dict(source=URL, sha256=SS, protocol=EXT, counts=result))
    print(result)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
