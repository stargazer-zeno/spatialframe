"""Freeze original within-image pairs without inspecting target sets.

python -BI scripts/mq96_blind.py NEW_DIR
Produces a local feature projection and the split/eligibility receipt.
"""
from collections import Counter
import gzip
from itertools import combinations
import json
from pathlib import Path
import sys
if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from mq96_input import PLAN, ROOT, REV, REFS, PINS, blind_rows, fetch, held, digest, require, write

MODES = ("all", "spatial", "horizontal", "new", "cross_ref")


def groups(rows, known):
    for i, j in combinations(range(len(rows)), 2):
        a, b = rows[i], rows[j]
        if a[2] == b[2]:
            continue
        tags = ["all"]
        if a[4] and b[4]:
            tags.append("spatial")
            if a[5] and b[5]:
                tags.append("horizontal")
            if a[2] not in known and b[2] not in known:
                tags.append("new")
            if a[0] != b[0]:
                tags.append("cross_ref")
        yield i, j, tags


def vocabulary(data):
    return {r[2] for im, rows in data.items() if not held(im) for r in rows}


def project(data):
    known = vocabulary(data)
    result = {}
    for is_hold, fold in ((False, "fit"), (True, "hold")):
        stats = Counter()
        for im in sorted(data):
            if held(im) != is_hold:
                continue
            rows = data[im]
            stats["images"] += 1
            stats["references"] += len({r[0] for r in rows})
            stats["rows"] += len(rows)
            stats["spatial_rows"] += sum(r[4] for r in rows)
            stats["lr_rows"] += sum(r[5] for r in rows)
            stats["blank"] += sum(not r[3] for r in rows)
            stats["duplicate_within_image"] += len(rows)-len({r[2] for r in rows})
            if is_hold:
                stats["train_text_seen"] += sum(r[2] in known for r in rows)
            c = Counter()
            for i, j, tags in groups(rows, known):
                c.update(tags)
            for k in MODES:
                stats[k+"_pairs"] += c[k]
                stats[k+"_images"] += int(c[k] > 0)
        result[fold] = dict(stats)
    return result


def codes():
    return {name: digest(Path(__file__).with_name(name)) for name in ("mq96_input.py", "mq96_blind.py")}


def load(root):
    seal = json.loads((root/"seal.json").read_bytes())
    p = root/"tokens.jsonl.gz"
    require(digest(ROOT/"protocol.md") == PLAN == seal["protocol"] and
            digest(p) == seal["local"] and seal["code"] == codes() and seal["rev"] == REV, "blind pin")
    with gzip.open(p, "rt") as f:
        data = dict(map(json.loads, f))
    require(project(data) == seal["counts"], "frozen groups")
    return data


def run(out):
    require(not out.exists() and digest(ROOT/"protocol.md") == PLAN, "preflight")
    data = blind_rows(fetch(REFS))
    counts = project(data)
    out.mkdir()
    p = out/"tokens.jsonl.gz"
    with gzip.open(p, "xt", compresslevel=2) as f:
        for im in sorted(data):
            print(json.dumps([im, data[im]], separators=(",", ":")), file=f)
    write(out/"seal.json", dict(counts=counts, rev=REV, protocol=PLAN, local=digest(p), code=codes()))
    write(out/"support.json", dict(counts=counts, revision=REV, sources=PINS, protocol=PLAN))
    print(out.resolve(), digest(out/"seal.json"))
    for k, v in counts.items():
        print(k, v)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
