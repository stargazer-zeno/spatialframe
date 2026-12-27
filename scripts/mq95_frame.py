"""Freeze MQ95 pairs using only MQ94 projections before opening GQA answers.

python -BI scripts/mq95_frame.py MQ94_RUN NEW_DIR
Writes local pair IDs, fresh flags and aggregate support. Row numbers never
enter either predictor. Repeated original rows are retained.
"""
from collections import defaultdict
import gzip
import itertools
import json
from pathlib import Path
import sys
if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from mq94_stream import digest, require
from mq94_panels import Row, held
from mq94_support import write

ROOT = Path(__file__).resolve().parents[1]/"reports"
PLAN = "cbd67a9f04f02da579305e20d58c46676857a72e6fb814d8c3b36db9e12e1c3f"
MODES = ("verify", "choose")


def verify_inputs(base):
    require(digest(ROOT/"mq95_binding/protocol.md") == PLAN, "protocol")
    for name in ("coverage.json", "sources.json"):
        require(digest(base/"score"/name) == digest(ROOT/"mq94_support"/name), "MQ94 report")
    return json.loads((base/"score/sources.json").read_bytes())["sources"]


def horizontal(base, i, source):
    f = base/"shards"/f"{i}.jsonl.gz"
    info = json.loads((base/"shards"/f"{i}.json").read_bytes())
    require(all(info[k] == v for k, v in source.items()) and info["local"] == digest(f), "projection")
    with gzip.open(f, "rt") as g:
        for row in map(json.loads, g):
            if row[3] in MODES and row[4] == "X":
                yield row


def frame(rows):
    buckets = defaultdict(list)
    for uid, im, r in rows:
        if r.flags & 7 != 7:
            continue
        x, y = (r.a, r.b) if r.forward else (r.b, r.a)
        for slot, (a, b) in enumerate(((x, y), (y, x))):
            buckets[im, r.mode, r.template, slot, a].append((b, uid, r.text))
    return buckets


def combinations(groups, known):
    for (im, mode, _, slot, _), items in groups.items():
        for (x, u, s), (y, v, t) in itertools.combinations(items, 2):
            if x != y:
                yield [im, mode, slot, u, v, int(s != t and s not in known and t not in known)]


def run(base, out):
    sources = verify_inputs(base)
    out.mkdir()
    known, eligible = set(), set()
    rows, files = [], {}
    for i in range(10):
        files[str(i)] = digest(base/"shards"/f"{i}.jsonl.gz")
        p = base/"shards"/f"{i}.jsonl.gz"
        with gzip.open(p, "rt") as g:
            known.update(r[7] for r in map(json.loads, g) if r[3] in MODES and not held(r[0]))
        for j, (im, *r) in enumerate(horizontal(base, i, sources[i+1])):
            require(j < 1000000, "range")
            rows.append((1000000*i+j, im, Row(*r)))
    require(len(rows) == 265609+72547, "grounded X")
    groups = frame(rows)
    images = defaultdict(set)
    counts = defaultdict(int)
    path = out/"pairs.jsonl.gz"
    with gzip.open(path, "xt") as g:
        for pair in combinations(groups, known):
            im, mode, _, u, v, new = pair
            eligible.update([u, v])
            key = ("hold" if held(im) else "fit")
            counts[key+"_"+mode+"_pairs"] += 1
            for k in (key, key+"_"+mode):
                images[k].add(im)
                if new:
                    images[k+"_fresh"].add(im)
            print(json.dumps(pair), file=g)
    counts.update({k: len(v) for k, v in images.items()})
    for k, expected in dict(fit=7888, hold=3336, hold_verify=3165, hold_choose=1382, hold_fresh=1300,
                            hold_verify_fresh=1195, hold_choose_fresh=215).items():
        require(counts[k] == expected, "cohort "+k)
    counts["unique_rows"] = len(eligible)
    write(out/"eligible.json", sorted(eligible))
    seal = dict(plan=PLAN, source=digest(Path(__file__)), inputs=files, pairs=digest(path),
                ids=digest(out/"eligible.json"), support=counts)
    write(out/"seal.json", seal)
    print(out.resolve(), counts, digest(out/"seal.json"))


def load(frame):
    data = json.loads((frame/"seal.json").read_bytes())
    require(data["plan"] == PLAN and data["source"] == digest(Path(__file__)) and
            digest(frame/"pairs.jsonl.gz") == data["pairs"] and
            digest(frame/"eligible.json") == data["ids"], "pair pin")
    return data


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
