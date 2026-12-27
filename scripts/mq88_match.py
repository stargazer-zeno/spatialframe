"""Select opposite contact assignments without repeated clips for MQ88.

Called by mq88_audit.py. Input indices always refer to private training rows.
The graph is undirected because one clip can occur on either side of a pair.
"""
from collections import defaultdict
from hashlib import sha256
from itertools import product

from mq75_data import SEED, require


def key(row):
    return tuple(t["name"] for t in row["targets"]), tuple(row["classes"])


def clip(row):
    return row["video"], row["clip"]


def tie(rows, pair):
    a, b = pair
    return sha256(f"{SEED}:{rows[a]['file']}:{rows[b]['file']}".encode()).digest()


def possible(rows, ids):
    groups = defaultdict(lambda: ([], []))
    for i in ids:
        r = rows[i]
        require(len(r["gold"]) == 2 and r["gold"][0] == -r["gold"][1]
                and r["gold"][0] in (-1, 1), "two unique hand labels")
        groups[key(r)][int(r["gold"][0] > 0)].append(i)
    return sorted((p for a, b in groups.values() for p in product(a, b)),
                  key=lambda pair: tie(rows, pair))


def subsets(rows, edges):
    same, across = [], []
    for a, b in edges:
        if rows[a]["person"] != rows[b]["person"]:
            across.append((a, b))
        elif clip(rows[a]) != clip(rows[b]):
            same.append((a, b))
    held = [(a, b) for a, b in across if rows[a]["fold"] == rows[b]["fold"]]
    fixed = [(a, b) for a, b in held if rows[a]["order"] == rows[b]["order"]
             and rows[a]["xorder"] == rows[b]["xorder"]]
    strict = [(a, b) for a, b in fixed if rows[a]["near"] == rows[b]["near"]]
    local = [(a, b) for a, b in edges if rows[a]["local"] and rows[b]["local"]]
    ready = [(a, b) for a, b in strict if rows[a]["local"] and rows[b]["local"]]
    return dict(any=edges, cross=across, fold=held, fixed=fixed, strict=strict,
                within=same, local=local, ready=ready)


def graph_edges(rows, edges, unit):
    # Edges arrive in deterministic digest order. Parallel edges are interchangeable.
    chosen = {}
    for a, b in edges:
        x, y = sorted([unit(rows[a]), unit(rows[b])])
        if x != y:
            chosen.setdefault((x, y), (a, b))
    return chosen


def maximum(rows, edges, unit):
    import networkx as nx
    graph = nx.Graph()
    choices = graph_edges(rows, edges, unit)
    graph.add_edges_from(choices)
    matched = []
    for nodes in nx.connected_components(graph):
        g = nx.Graph()
        g.add_edges_from(sorted((a, b) for a in nodes for b in graph[a] if a < b))
        for x, y in nx.max_weight_matching(g, maxcardinality=True):
            matched.append(choices[tuple(sorted((x, y)))])
    require(len({unit(rows[i]) for p in matched for i in p}) == 2 * len(matched),
            "repeated source unit")
    return sorted(matched, key=lambda p: tie(rows, p))


def first_each(rows, matched):
    first = {}
    for a, b in matched:
        require(rows[a]["fold"] == rows[b]["fold"], "inconsistent folds")
        first.setdefault(rows[a]["fold"], (a, b))
    return [first[k] for k in sorted(first)]
