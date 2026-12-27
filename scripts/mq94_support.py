"""Seal pooled support on all ten official GQA train projections.

python -BI scripts/mq94_support.py GRAPH SHARDS NEW_DIR
Only aggregate counts and the original public source fingerprints are exported.
"""
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import sys
if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from mq94_graph import digest
from mq94_project import load
from mq94_stream import require, MEMBERS, ARCHIVES
from mq94_panels import Row, summarize

ROOT = Path(__file__).resolve().parents[1]/"reports/mq94_support"
PINS = {"protocol.md": "1bf0013d35daf34f643c369fddf0008670d0e719d052dec5c14f423b4254618e",
        "extension.md": "b6c4e8d1372cf63d57e0241b8c82f8e07beb7d67c7321730dc9a7a912f3dee5c"}


def public_source(meta, i):
    source = {k: meta[k] for k in ("member", "offset", "bytes", "raw_bytes", "crc32", "archive",
                                   "etag", "deflate", "raw")}
    expected = "train_sceneGraphs.json" if i == 10 else f"train_all_questions/train_all_questions_{i}.json"
    arc, _, etag = ARCHIVES[int(i == 10)]
    require(source["member"] == expected and (source["archive"], source["etag"]) == (arc, etag)
            and tuple(source[k] for k in ("offset", "bytes", "raw_bytes", "crc32")) == MEMBERS[i],
            "wrong shard")
    return source


def pool(graph, shards):
    graphs = load(graph)
    origin = json.loads((graph/"graph.json").read_bytes())
    sources = [public_source(origin, 10)]
    stats = Counter()
    images = defaultdict(list)
    project = digest(Path(__file__).with_name("mq94_project.py"))
    pin = digest(graph/"graph.json")
    for i in range(10):
        meta = json.loads((shards/f"{i}.json").read_bytes())
        f = shards/f"{i}.jsonl.gz"
        require(meta["graph"] == pin and meta["source"] == project and digest(f) == meta["local"],
                "shard provenance")
        sources.append(public_source(meta, i))
        stats.update(meta["counts"])
        audit = Counter()
        with gzip.open(f, "rt") as stream:
            for raw in stream:
                im, *values = json.loads(raw)
                row = Row(*values)
                require(im in graphs and row.a < row.b and row.a in graphs[im][2]
                        and row.b in graphs[im][2] and 0 <= row.flags <= 31, "row")
                audit["op_"+row.mode+"_"+row.family] += 1
                images[im].append(row)
        require(sum(audit.values()) == meta["counts"]["stored"]
                and all(meta["counts"].get(k) == v for k, v in audit.items()), "row counts")
    stats["unmapped_pair"] += 0
    stats["no_graph"] += 0
    stats["outside_direct"] = stats["grounded"]-sum(v for k, v in stats.items() if k.startswith("kept_"))
    stats["images_stored"] = len(images)
    stats["images_scene"] = len(graphs)
    stats["objects_scene"] = sum(len(v[2]) for v in graphs.values())
    require(stats["objects_scene"] == origin["objects"] and
            stats["two_pointers"] == stats["grounded"] + stats["unmapped_pair"], "population")
    return graphs, images, sources, stats


def write(path, data):
    with path.open("x") as stream:
        print(json.dumps(data, indent=2, sort_keys=True, allow_nan=False), file=stream)


def run(graph, shards, out):
    require(all(digest(ROOT/k) == v for k, v in PINS.items()), "plan")
    graphs, images, source, stats = pool(graph, shards)
    summary = summarize(images, graphs)
    out.mkdir()
    write(out/"sources.json", {"plans": PINS, "sources": source})
    write(out/"coverage.json", {"counts": stats, **summary})
    print(out.resolve(), "total", stats["total"], "graphs", stats["images_scene"])
    for name, group in summary["panels"].items():
        print(name, [{k: v[k] for k in ("images", "groups", "pairs", "images_strict", "rule_macro",
                                        "images_both_new")} for v in (group["fit"], group["hold"])])
    print("extra", summary["extra"])
    print("gates", summary["gates"], "needed", summary["needed"])


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
