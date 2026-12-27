"""Freeze eligible CLEVR count/exist rows, then isolate answers and identities.

Called by mq98_read on training questions already pinned against MQ97.
Publish only frame/support.json and frame/audit.json. The local streams
separate observable states, private evaluation keys and observed responses.
"""
from collections import Counter, defaultdict
import gzip
from itertools import zip_longest
import json
from pathlib import Path
import sys
if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from mq97_input import digest, held, program, record, require, write
from mq97_trace import ATTRS, OPP, execute, answer
from mq98_read import ROOT

PLAN = "af30811a064ab2312a3bb4bc63a0bbbe024a854e505691a5a2b853dfdefb135b"
TASKS = ("count", "exist")


def strip(ops, node):
    filters = []
    while ops[node][0].startswith("filter_"):
        op, dep, value = ops[node]
        filters.append((ATTRS.index(op[7:]), value))
        node = dep[0]
    return node, filters


def select(ops):
    if ops[-1][0] not in TASKS:
        return None
    idx, target = strip(ops, ops[-1][1][0])
    if ops[idx][0] != "relate":
        return None
    ref = ops[idx][1][0]
    require(ops[ref][0] == "unique", "nonunique anchor operator")
    parent, visible = strip(ops, ops[ref][1][0])
    return idx, ref, parent, target, visible


def chain(ops, root):
    return ops[root][0] == "relate" or any(chain(ops, i) for i in ops[root][1])


def matches(values, filters):
    return all(values[i] == value for i, value in filters)


def view(ops, attrs, edges):
    idx, ref, parent, target, visible = select(ops)
    d = ops[idx][2]
    order = sorted(range(len(attrs)), key=lambda i: (len(edges[d][i]), i))
    pool = [i for i, a in enumerate(order) if matches(attrs[a], target)]
    shape = [(i, v) for i, v in visible if i == 0]
    def domain(conditions):
        return [i for i, a in enumerate(order) if matches(attrs[a], conditions)]
    points = []
    ties = 0
    for j, a in enumerate(order):
        left = [i for i in pool if order[i] in edges[d][a]]
        right = [i for i in pool if order[i] in edges[OPP[d]][a]]
        missing = [i for i in pool if i != j and i not in left and i not in right]
        require(len(left)+len(right)+len(missing)+(j in pool) == len(pool), "inverse relation")
        require(left == pool[:len(left)] and (not points or len(left) >= points[-1]), "non-monotone")
        points.append(len(left))
        ties += len(missing)
    state = [ops[-1][0], d, int(chain(ops, parent)), pool, points, domain(shape), domain(visible)]
    return state, order, ties


def resolve(ops, attrs, edges, state, order, expected):
    values = execute(ops, attrs, edges)
    require(answer(values[-1]) == expected, "official answer")
    a = values[select(ops)[1]]
    r = order.index(a)
    full = [i for i, v in enumerate(order) if attrs[v] == attrs[a]]
    k = state[4][r]
    y = k if state[0] == "count" else int(bool(k))
    require(r in full and set(full) <= set(state[6]) <= set(state[5]), "anchor truth excluded")
    require(int(values[-1]) == y, "terminal replay")
    return [r, y, full]


def sources():
    return {name: digest(Path(__file__).with_name(name)) for name in ("mq98_read.py", "mq98_extract.py")}


def verify(root):
    s = json.loads((root/"seal.json").read_bytes())
    require(s["code"] == sources() and digest(ROOT/"mq98_policy/protocol.md") == PLAN == s["plan"],
            "frozen code and plan")
    require(set(s["files"]) == {"support.json", "audit.json", "keys.gz", "labels.gz", "states.gz"} and
            all(digest(root/p) == h for p, h in s["files"].items()), "frozen data")
    return json.loads((root/"support.json").read_bytes())


def frames(path):
    verify(path)
    with gzip.open(path/"keys.gz", "rt") as ks, gzip.open(path/"labels.gz", "rt") as ys, \
            gzip.open(path/"states.gz", "rt") as xs:
        for lines in zip_longest(ks, xs, ys):
            require(all(lines), "truncated row")
            yield tuple(map(json.loads, lines))


def extract(base, out, stream, meta, upstream):
    require(PLAN == digest(ROOT/"mq98_policy/protocol.md"), "plan")
    out.mkdir()
    rows = defaultdict(list)
    known = set()
    totals = Counter()
    with gzip.open(base/"blind/frame.gz", "rt") as f:
        for q, frame in zip_longest(stream, f):
            require(q is not None and frame is not None, "incomplete source")
            ops = program(q)
            current = record(q, ops)
            require(current == json.loads(frame), "MQ97 row alignment")
            im, idx, text = current[:3]
            if not held(im):
                known.add(text)
            totals["questions"] += 1
            name = ops[-1][0]
            if name in TASKS:
                totals[name] += 1
                if select(ops) is not None:
                    totals[name+"_kept"] += 1
                    rows[im].append((idx, text, ops, q["answer"]))
    require(upstream["questions"] == meta and totals["questions"] == 699989, "source")
    result = dict(protocol=PLAN, questions=meta, population=dict(totals))
    for flag, fold in ((0, "fit"), (1, "hold")):
        c = Counter()
        for im, entries in rows.items():
            if held(im) != flag:
                continue
            groups = defaultdict(list)
            for _, text, ops, _ in entries:
                task = ops[-1][0]
                groups[task].append(text)
                if text not in known:
                    groups[task+"_new"].append(text)
            c["images"] += 1
            c["both"] += all(t in groups for t in TASKS)
            for k, v in groups.items():
                c[k+"_images"] += 1
                c[k+"_rows"] += len(v)
                c[k+"_multiple"] += len(set(v)) >= 2
                c[k+"_duplicate"] += len(v)-len(set(v))
        result[fold] = dict(c)
    with gzip.open(out/"keys.gz", "xt", compresslevel=2) as f:
        for im in sorted(rows):
            for idx, text, *_ in rows[im]:
                print(json.dumps([im, idx, text, int(text not in known)]), file=f)
    write(out/"support.json", result)
    keypin = digest(out/"keys.gz")
    print("population frozen", keypin, result["fit"], result["hold"], flush=True)
    audit = Counter()
    with gzip.open(base/"trace/scenes.gz", "rt") as f:
        scenes = {im: (attrs, edges) for im, attrs, edges in map(json.loads, f) if im in rows}
    with gzip.open(out/"states.gz", "xt", compresslevel=2) as xs, \
            gzip.open(out/"labels.gz", "xt", compresslevel=2) as ys:
        for im in sorted(rows):
            for idx, text, ops, expected in rows[im]:
                state, order, ties = view(ops, *scenes[im])
                label = resolve(ops, *scenes[im], state, order, expected)
                audit["unoriented_candidate_pairs"] += ties
                audit[state[0]+"_matched"] += 1
                audit["hypotheses"] += len(order)
                print(json.dumps(state, separators=(",", ":")), file=xs)
                print(json.dumps(label, separators=(",", ":")), file=ys)
    require(digest(out/"keys.gz") == keypin, "key mutation")
    write(out/"audit.json", dict(verified=dict(audit), plan=PLAN))
    write(out/"seal.json", dict(code=sources(), plan=PLAN, files={n: digest(out/n)
          for n in ("keys.gz", "labels.gz", "states.gz", "support.json", "audit.json")}))
    print("joined", dict(audit), digest(out/"seal.json"), out.resolve())
