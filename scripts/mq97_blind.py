"""Freeze the CLEVR train population before checking object roles.

python -BI scripts/mq97_blind.py NEW_DIR
Private ordinal and text digests stay local. Publish only support.json.
"""
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from mq97_input import PLAN, ROOT, digest, held, program, record, records, require, write


def summarize(path):
    seen = set()
    counts = [Counter(), Counter()]
    freq = defaultdict(lambda: defaultdict(set))
    with gzip.open(path, "rt") as f:
        for line in f:
            im, _, text, rel, n, main = json.loads(line)
            if not held(im):
                seen.add(text)
    with gzip.open(path, "rt") as f:
        for line in f:
            im, _, text, rel, n, main = json.loads(line)
            c = counts[held(im)]
            for k, flag in (("all", 1), ("spatial", rel), ("local", n), ("main", main)):
                if flag:
                    c[k+"_rows"] += 1
                    freq[im][k].add(text)
                    if text not in seen:
                        freq[im][k+"_new"].add(text)
            c["local_steps"] += n
    require(len(freq) == 70000, "train image count")
    for im, group in freq.items():
        c = counts[held(im)]
        for k, texts in group.items():
            c[k+"_distinct"] += len(texts)
            for m in (1, 2, 3):
                c[k+"_images_ge"+str(m)] += int(len(texts) >= m)
    return dict(fit=dict(counts[0]), hold=dict(counts[1]))


def code():
    return {f: digest(Path(__file__).with_name(f)) for f in ("mq97_input.py", "mq97_blind.py")}


def verify(root):
    p = root/"frame.gz"
    s = json.loads((root/"seal.json").read_bytes())
    require(PLAN == digest(ROOT/"protocol.md") == s["protocol"] and code() == s["code"] and
            s["frame"] == digest(p) and s["support"] == digest(root/"support.json"), "seal")
    return json.loads((root/"support.json").read_bytes())


def run(out):
    require(not out.exists() and PLAN == digest(ROOT/"protocol.md"), "preflight")
    out.mkdir()
    p, meta = out/"frame.gz", {}
    seen = set()
    with gzip.open(p, "xt", compresslevel=2) as stream:
        for q in records("questions", meta):
            r = record(q, program(q))
            require(r[1] not in seen, "duplicate question")
            seen.add(r[1])
            print(json.dumps(r, separators=(",", ":")), file=stream)
    require(len(seen) == 699989, "train question count")
    counts = summarize(p)
    write(out/"support.json", dict(counts=counts, questions=meta, protocol=PLAN))
    write(out/"seal.json", dict(protocol=PLAN, frame=digest(p), code=code(),
                                support=digest(out/"support.json")))
    print("sealed", digest(out/"seal.json"), out.resolve())
    for fold, c in counts.items():
        print(fold, {k: v for k, v in c.items() if "main" in k or "local" in k})


if __name__ == "__main__":
    run(Path(sys.argv[1]))
