"""Stream the pinned GQA train split into separate local question and label tables.

python -BI scripts/mq95_extract.py MQ94_RUN FRAME DEST START STOP
Every grounded X row must match the answer-blind MQ94 projection. START:STOP
is a half-open shard range. Only keyed fingerprints and audit codes persist.
"""
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import sys
import time
if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from mq94_project import operation, project, load as graphs, WORDS, SPAN
from mq94_stream import digest, member, records, require
from mq94_support import write, public_source
from mq95_frame import MODES, verify_inputs, horizontal, load


def words(s):
    return WORDS.findall(s.lower())


def fingerprint(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:32]


def directions(s):
    return "".join(w[0] for w in words(s) if w in ("left", "right"))


def answer(mode, raw):
    s = raw.lower().strip()
    options = ({"yes": 1, "no": -1} if mode == "verify" else
               {"left": 1, "right": -1, "to the left of": 1, "to the right of": -1})
    return options.get(s, 0)


def profile(text, ann):
    spans = sorted((int(m[1]), int(m[2]) if m[2] else int(m[1])+1)
                   for m in (SPAN.fullmatch(k) for k in ann))
    (a, b), (c, d) = spans
    tokens = text.split()
    require(0 <= a < b <= c < d <= len(tokens), "mention")
    mentions = [fingerprint(" ".join(words(" ".join(tokens[u:v])))) for u, v in spans]
    remaining = [fingerprint(" ".join(tokens[:u]+["<obj>"]+tokens[v:])) for u, v in spans]
    return mentions, remaining, directions(" ".join(tokens[b:c]))


def geometry(mode, cue, first_left):
    if mode == "verify" and cue in ("l", "r"):
        return 1 if (cue == "l") == first_left else -1
    if mode == "choose" and cue in ("lr", "rl"):
        return 1 if first_left else -1
    return 0


def blind(q, row, boxes):
    im, a, b, mode, _, _, forward, text, template, _ = row
    raw = q["question"]
    mentions, masked, cue = profile(raw, q["annotations"]["question"])
    x, y = (a, b) if forward else (b, a)
    left, right = boxes[im][2][x][0], boxes[im][2][y][0]
    geo = geometry(mode, cue, left < right) if left != right else 0
    return dict(im=im, mode=mode, template=template, text=text, objects=[x, y], mentions=mentions,
                masked=masked, cue=cue, geo=geo, seen_words=[fingerprint(t) for t in words(raw)])


def risk(q):
    # Only for the leakage audit. Neither role nor detailed type is a feature.
    fields = q["semantic"][-1]["argument"].split(",")
    role = fields[2].strip().split()[0] if len(fields) == 3 and fields[2].strip() else "?"
    code = directions(fields[1]) if len(fields) == 3 else ""
    return [role if role in ("s", "o") else "?", code, q["types"]["detailed"]]


def one(i, base, frame, dest, boxes, source, eligible):
    start = time.time()
    meta, counts = {}, Counter()
    old = iter(horizontal(base, i, source))
    entry = dest/str(i)
    entry.mkdir()
    print("start", i, flush=True)
    with (gzip.open(entry/"inputs.gz", "xt", compresslevel=2) as x,
          gzip.open(entry/"gold.gz", "xt", compresslevel=2) as y,
          gzip.open(entry/"risk.gz", "xt", compresslevel=2) as r):
        for _, q in records(member(i, meta)):
            counts["source_rows"] += 1
            op = operation(q["semantic"])
            if not op or op[0] not in MODES:
                continue
            mode, family = op
            counts["direct_"+mode] += 1
            natural = directions(q["question"])
            if natural:
                counts["text_"+mode] += 1
            if family != "X":
                if natural:
                    counts["text_outside_"+mode] += 1
                continue
            counts["X_"+mode] += 1
            row = project(q, boxes, Counter())
            uid, flags = -counts["source_rows"], 0
            if row is not None:
                require(row == next(old, None), "projection changed")
                uid = 1000000*i+counts["grounded"]
                counts["grounded"] += 1
                flags = row[5]
                if uid in eligible:
                    record = blind(q, row, boxes)
                    print(json.dumps([uid, record], separators=(",", ":")), file=x)
                    counts["inputs"] += 1
            obs = [uid, mode, flags, uid in eligible, natural, *risk(q)]
            print(json.dumps(obs, separators=(",", ":")), file=r)
            print(json.dumps([uid, answer(mode, q["answer"])]), file=y)
    require(next(old, None) is None and public_source(meta, i) == source, "source drift")
    seal = dict(source=source, counts=counts, frame=digest(frame/"seal.json"),
                code=digest(Path(__file__)), files={p.name: digest(p) for p in entry.glob("*.gz")})
    write(entry/"seal.json", seal)
    print(i, counts["source_rows"], counts["grounded"], counts["inputs"], round(time.time()-start, 2),
          digest(entry/"seal.json"), flush=True)


def run(base, frame, dest, first, stop):
    require(0 <= first < stop <= 10, "shards")
    sources = verify_inputs(base)
    plan = load(frame)
    eligible = set(json.loads((frame/"eligible.json").read_bytes()))
    boxes = graphs(base/"graph")
    dest.mkdir(exist_ok=True)
    for i in range(first, stop):
        require(digest(base/"shards"/f"{i}.jsonl.gz") == plan["inputs"][str(i)], "wrong input")
        one(i, base, frame, dest, boxes, sources[i+1], eligible)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:4]), *map(int, sys.argv[4:]))
