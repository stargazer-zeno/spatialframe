"""Project only GQA train question inputs and coarse operation families.

python -BI scripts/mq94_project.py GRAPH OUT_DIR START STOP
Use disjoint half-open ranges in 0..10. Compact rows are local audit data,
not model features. Each successful shard receives a separate receipt.
"""
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import re
import sys
import time
if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from mq94_stream import digest, member, records, require

VOCAB = {"X": {"to the left of", "to the right of"}, "Y": {"above", "below"},
         "Z": {"in front of", "behind"},
         "H": {"holding", "wearing", "carrying", "looking at", "touching", "eating", "riding"}}
WORDS = re.compile("[a-z0-9]+")
SPAN = re.compile(r"(\d+)(?::(\d+))?")


def pointers(ann, text):
    if len(ann) != 2:
        return None
    items = []
    for pos, key in ann.items():
        m = SPAN.fullmatch(pos)
        if not m or not isinstance(key, str) or not key or key == "-":
            return None
        a = int(m[1])
        b = int(m[2]) if m[2] else a+1
        items.append((a, b, key))
    (a, b, x), (c, d, y) = sorted(items)
    words = text.split()
    if not (x != y and 0 <= a < b <= c < d <= len(words)):
        return None
    return x, y, " ".join(words[:a]+["obj"]+words[b:c]+["obj"]+words[d:])


def operation(prog):
    if not prog or prog[0]["operation"] != "select" or prog[0]["dependencies"]:
        return None
    last = prog[-1]
    k = last["operation"]
    if len(prog) == 2 and k in ("choose rel", "verify rel") and last["dependencies"] == [0]:
        fields = last["argument"].split(",")
        family = "?"
        if len(fields) == 3:
            options = {s.strip().lower() for s in fields[1].split("|")}
            if len(options) == (1 if k == "verify rel" else 2):
                family = next((f for f, values in VOCAB.items() if options <= values), "?")
        return k.split()[0], family
    if (len(prog) == 3 and prog[1]["operation"] == "select" and not prog[1]["dependencies"]
            and last["dependencies"] == [0, 1]):
        head, _, attr = k.partition(" ")
        if head in ("same", "different", "choose") and attr:
            return "compare" if head == "choose" else "attribute", attr
    return None


def lexical(text):
    words = set(WORDS.findall(text.lower()))
    for label, cues in (("X", {"left", "right"}), ("Y", {"above", "below"}), ("Z", {"behind", "front"})):
        if words & cues:
            return label
    return "H"


def box_flags(w, h, v, z):
    dx, dy = z[0]-v[0], v[1]-z[1]
    return (int(v[2] and z[2]) + 2*int(v[3] and z[3]) + 4*int(abs(dx)*1000 >= 35*w)
            + 8*int(abs(dy)*1000 >= 35*h) + 16*int(dx*dy < 0))


def key(text):
    return hashlib.sha256(" ".join(WORDS.findall(text.lower())).encode()).hexdigest()[:32]


def project(q, graphs, counts):
    counts["total"] += 1
    im = q["imageId"]
    graph = graphs.get(im)
    if graph is None:
        counts["no_graph"] += 1
    prog = operation(q["semantic"])
    if prog:
        counts["raw_"+prog[0]] += 1
    ptr = pointers(q["annotations"]["question"], q["question"])
    if not ptr:
        return None
    counts["two_pointers"] += 1
    x, y, template = ptr
    if graph is None or x not in graph[2] or y not in graph[2]:
        counts["unmapped_pair"] += 1
        return None
    counts["grounded"] += 1
    if prog is None:
        return None
    a, b = sorted((x, y))
    mode, family = prog
    counts["kept_"+mode] += 1
    counts["op_"+mode+"_"+family] += 1
    if family == "?":
        return None
    flags = box_flags(graph[0], graph[1], graph[2][a], graph[2][b])
    return [im, a, b, mode, family, flags, int(x == a), key(q["question"]), key(template), lexical(q["question"])]


def load(graph):
    x = json.loads((graph/"graph.json").read_bytes())
    f = graph/"centers.jsonl.gz"
    require(x["local"] == digest(f) and x["member"] == "train_sceneGraphs.json", "scene input")
    with gzip.open(f, "rt") as stream:
        graphs = {im: data for im, *data in map(json.loads, stream)}
    require(len(graphs) == x["images"], "image count")
    return graphs


def run(graph, out, first, stop):
    require(0 <= first < stop <= 10, "training shard")
    graphs = load(graph)
    out.mkdir(exist_ok=True)
    for i in range(first, stop):
        start = time.time()
        meta, counts = {}, Counter()
        f = out/f"{i}.jsonl.gz"
        print("starting", i, flush=True)
        with gzip.open(f, "xt", compresslevel=2) as writer:
            for _, q in records(member(i, meta)):
                row = project(q, graphs, counts)
                if row is not None:
                    print(json.dumps(row, separators=(",", ":")), file=writer)
                    counts["stored"] += 1
        meta.update(local=digest(f), counts=counts, graph=digest(graph/"graph.json"),
                    source=digest(Path(__file__)))
        with (out/f"{i}.json").open("x") as target:
            print(json.dumps(meta, indent=2, sort_keys=True), file=target)
        print(i, counts["total"], counts["stored"], int(time.time()-start), meta["raw"], flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]))
