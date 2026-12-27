"""Post-protocol falsification of a paired set-ranking objective.

python -BI scripts/mq96_stress.py BLIND TARGETS SCORE OUTPUT.json
Count differing candidates, cardinality and a combined count/position control
in the unchanged primary and novel-text groups. Never select on these labels.
"""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
import mq96_blind as blind
import mq96_stats as stats
import mq96_targets as targets
from mq96_input import held, write, require


def sized(row, boxes, lex, n):
    pool, _, _ = stats.pick(row, boxes, lex)

    def rank(a):
        i, _, x, y, w, h = a
        u, v = x+w/2, y+h/2
        d = {"l": u, "r": -u, "t": v, "b": -v, "": -w*h}[row[6]]
        return (i not in pool, d, x, y, w, h, i)

    return frozenset(a[0] for a in sorted(boxes, key=rank)[:n])


def flags(a, b):
    shared = bool(a & b) and a != b
    return dict(shared=shared, shared_one=shared and len(a ^ b) == 1,
                shared_many=shared and len(a ^ b) >= 2, unequal=len(a) != len(b),
                equal_shared=shared and len(a) == len(b))


def run(b, t, s, out):
    data = blind.load(b)
    names, scenes = targets.load(t, b, data)
    lex = stats.lexicon(names)
    known = blind.vocabulary(data)
    table, default = stats.fit_counts(data, scenes)
    expected = json.loads((s/"summary.json").read_bytes())
    result = {}
    for h, fold in ((False, "fit"), (True, "hold")):
        support, total, macro = (defaultdict(Counter) for _ in range(3))
        for im, rows in data.items():
            if held(im) != h:
                continue
            boxes, ys = scenes[im]
            pred = [sized(r, boxes, lex, table.get(r[7], default)) for r in rows]
            counts = defaultdict(Counter)
            for i, j, tags in blind.groups(rows, known):
                if "spatial" not in tags:
                    continue
                f = flags(ys[i], ys[j])
                joint = pred[i] == ys[i] and pred[j] == ys[j]
                f.update(pairs=True, count_edge=joint, count_edge_shared=joint and f["shared"])
                for name in ("spatial", "new") if "new" in tags else ("spatial",):
                    counts[name].update(f)
            for name, c in counts.items():
                total[name].update(c)
                support[name].update(k for k in c if c[k])
                macro[name].update({k: v/c["pairs"] for k, v in c.items()})
        result[fold] = {}
        for name, c in total.items():
            n = support[name]["pairs"]
            p = expected[fold][name]
            require(n == p["images"] and c["pairs"] == p["pairs"] and
                    c["shared"] == p["total"]["shared_change"] == c["shared_one"]+c["shared_many"], "events")
            rates = {k: round(v/n, 9) for k, v in macro[name].items()}
            result[fold][name] = dict(images=n, macro=rates, support=dict(support[name]), total=dict(c))
            print(fold, name, rates)
    write(out, result)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
