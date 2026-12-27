"""GQA position and repeated-name ceilings using MQ94 train projections.

python -BI scripts/mq97_gqa.py MQ94_RUN OUTPUT.json
Counts do not identify targets, necessary anchors or negative instances.
"""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys
if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from mq94_support import pool, require, write
from mq94_panels import held
from mq97_input import PLAN, ROOT, digest


def summarize(rows, obj):
    pos = [defaultdict(set), defaultdict(set)]
    repeat = set()
    c = Counter()
    for r in rows:
        a, b = (r.a, r.b) if r.forward else (r.b, r.a)
        pos[0][a].add(r.text)
        pos[1][b].add(r.text)
        c["rows"] += 1
        repeated = {i for i in (a, b) if not obj[i][3]}
        c["either_name_repeated"] += bool(repeated)
        c["both_names_repeated"] += len(repeated) == 2
        repeat.update(repeated)
    switch = {i for i in pos[0].keys() & pos[1].keys() if len(pos[0][i] | pos[1][i]) >= 2}
    c["images"] += 1
    c["two_positions_objects"] += len(switch)
    c["two_positions_images"] += bool(switch)
    c["any_name_repeat_images"] += bool(repeat)
    c["switch_and_repeat_images"] += bool(switch & repeat)
    c["switch_and_repeat_objects"] += len(switch & repeat)
    return c


def run(base, out):
    require(PLAN == digest(ROOT/"protocol.md"), "plan")
    graphs, data, sources, totals = pool(base/"graph", base/"shards")
    require(sources == json.loads((ROOT.parent/"mq94_support/sources.json").read_bytes())["sources"],
            "GQA source")
    result = dict(protocol=PLAN, total_train_questions=totals["total"], train_scene_images=len(graphs))
    for split, name in ((0, "fit"), (1, "hold")):
        c = defaultdict(Counter)
        for im, group in data.items():
            if held(im) != split:
                continue
            g = defaultdict(list)
            for r in group:
                if r.mode in {"choose", "verify"} and r.family in {"X", "Y", "Z"}:
                    for tag in ("all", r.mode, r.family, r.mode+"_"+r.family):
                        g[tag].append(r)
                    if r.family == "X" and r.flags & 7 == 7:
                        g["mq95_strict_X"].append(r)
            for k, rows in g.items():
                c[k].update(summarize(rows, graphs[im][2]))
        result[name] = dict(c)
        require(not c["mq95_strict_X"]["either_name_repeated"], "unique names")
        for key in ("all", "mq95_strict_X"):
            print(name, key, dict(c[key]))
    write(out, result)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
