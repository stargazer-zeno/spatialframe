"""Check whether public training actions can reverse hands without changing the query.

Usage: python -B -I scripts/mq18_actions.py INPUT_DIRECTORY > summary.json
Reads only pinned metadata described in reports/mq18_actions/README.md.
Outputs aggregate counts and leave-group-out control scores, no sequence data.
"""
import argparse
import ast
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import tarfile


HASH = {
    "program.tar": "67d234e396e8392c95234db5dd84b33163469419aa68117bf1c355ee7319d500",
    "train.txt": "cd205598f4f9c841a2fc496a131404d0141aa12bde8e7b49e3a0bec639080cd4",
    "object_raw.tar": "40bb71fb59e1288e5673f32c5bd8fdb501bef15e8b666005b4a6349549983cd2",
    "end.bin": "38b69b499642194593c9ad245a0b3d52516fea5f9cf2f35cbc142266cff2b3ee",
}


def tail_json(data, start, name):
    """Read one checked tar member from the pinned byte range without unpacking."""
    i = start - 167866368
    info = tarfile.TarInfo.frombuf(data[i:i + 512], "utf-8", "strict")
    if not info.isfile() or info.name != "object_affordance/" + name:
        raise ValueError(name)
    return json.loads(data[i + 512:i + 512 + info.size])


def load(folder):
    for name, digest in HASH.items():
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected version of {name}")
    tail = (folder / "end.bin").read_bytes()
    instances = set(tail_json(tail, 169838592, "instance_id.json"))
    tree = tail_json(tail, 169841152, "object_part_tree.json")
    with tarfile.open(folder / "object_raw.tar") as catalog:
        names = json.load(catalog.extractfile("object_raw/obj_desc.json"))
    parent = {}
    for root, parts in tree.items():
        for part in parts:
            if parent.setdefault(part, root) != root:
                raise ValueError("Multiple parents")
    seqs = (folder / "train.txt").read_text(encoding="utf-8").splitlines()
    if len(set(seqs)) != 431 or len(seqs) != 431:
        raise ValueError("Invalid training list")
    rows = []
    with tarfile.open(folder / "program.tar") as archive:
        for seq in seqs:
            member = "program/program_info/" + seq.replace("/", "++") + ".json"
            info = archive.getmember(member)
            if not info.isfile():
                raise ValueError("Invalid training record")
            for key, item in json.load(archive.extractfile(info)).items():
                rows.append((seq, ast.literal_eval(key), item))
    return select(rows, parent, {key: names[key]["obj_name"] for key in instances})


def ancestor(key, parent):
    seen = set()
    while key in parent:
        if key in seen:
            raise ValueError("Cyclic part tree")
        seen.add(key)
        key = parent[key]
    return key


def select(rows, parent, names):
    """Apply nested filters. Each row is one annotated program interval pair."""
    counts = Counter()
    strict, actions = [], []
    for seq, (left, right), item in rows:
        counts["segments"] += 1
        if left is None or right is None:
            continue
        counts["both"] += 1
        if max(left[0], right[0]) >= min(left[1], right[1]):
            continue
        counts["overlap"] += 1
        verbs = item["primitive_lh"], item["primitive_rh"]
        if any(v in (None, "", "?(unk)") for v in verbs) or verbs[0] == verbs[1]:
            continue
        counts["different_actions"] += 1
        actions.append((seq, *verbs))
        a, b = item["obj_list_lh"], item["obj_list_rh"]
        if not a or not b or len(a) != 1 or len(b) != 1:
            continue
        counts["one_each"] += 1
        x, y = ancestor(a[0], parent), ancestor(b[0], parent)
        if x == y:
            counts["same_id" if a == b else "same_instance_different_id"] += 1
            continue
        counts["different_instances"] += 1
        if not names[x] or not names[y]:
            raise ValueError("Missing instance name")
        if names[x] == names[y]:
            continue
        counts["strict"] += 1
        strict.append((seq, (verbs[0], names[x]), (verbs[1], names[y])))
    return dict(counts), actions, strict


def group(seq):
    return seq.split("/")[0].split("__")[1]


def majority(rows, unit):
    """Predict each hand independently from key frequencies outside its group."""
    total, local = Counter(), Counter()
    for seq, *pair in rows:
        for side, key in enumerate(pair):
            total[key, side] += 1
            local[unit(seq), key, side] += 1
    score = unknown = ties = 0
    for seq, *pair in rows:
        for side, key in enumerate(pair):
            own, other = (total[key, i] - local[unit(seq), key, i]
                          for i in (side, 1 - side))
            score += (own > other) + 0.5 * (own == other)
            unknown += own + other == 0
            ties += own == other > 0
    return dict(n=2 * len(rows), credit=score, unseen=unknown, seen_ties=ties)


def reversals(rows, paired):
    """Connect distinct sequences if at least one exact reverse occurs."""
    import networkx as nx

    positions = defaultdict(set)
    for seq, left, right in rows:
        if left == right:
            raise ValueError("Ambiguous targets")
        if paired:
            positions[left, right].add(seq)
        else:
            positions[left, 0].add(seq)
            positions[right, 1].add(seq)
    graph = nx.Graph()
    keys = set()
    for key, units in positions.items():
        reverse = key[::-1] if paired else (key[0], 1 - key[1])
        for a in units:
            for b in positions.get(reverse, ()):
                if a != b:
                    keys.add(frozenset(key) if paired else key[0])
                    graph.add_edge(a, b)

    def matching(edges):
        g = nx.Graph()
        g.add_edges_from(edges)
        return len(nx.max_weight_matching(g, maxcardinality=True))

    return dict(keys=len(keys), sequences=len(graph), edges=graph.number_of_edges(),
                disjoint=matching(graph.edges),
                same_group=matching((a, b) for a, b in graph.edges if group(a) == group(b)),
                cross_group=matching((a, b) for a, b in graph.edges if group(a) != group(b)))


def report(rows):
    return dict(segments=len(rows), sequences=len({r[0] for r in rows}),
                groups=len({group(r[0]) for r in rows}),
                leave_sequence=majority(rows, lambda x: x), leave_group=majority(rows, group),
                one=reversals(rows, False), both=reversals(rows, True))


def audit(folder):
    counts, actions, strict = load(folder)
    summary = dict(filters=counts, different_actions=report(actions))
    for label, rows in [("strict", strict),
                        ("no_hold", [r for r in strict if "hold" not in (r[1][0], r[2][0])])]:
        summary[label] = {
            "action": report([(s, l[0], r[0]) for s, l, r in rows]),
            "object": report([(s, l[1], r[1]) for s, l, r in rows]),
            "action_object": report(rows),
        }
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    print(json.dumps(audit(parser.parse_args().folder), indent=2, sort_keys=True))
