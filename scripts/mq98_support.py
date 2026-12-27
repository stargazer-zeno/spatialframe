"""Measure observable ambiguity for the two frozen tasks, without fitting.

python -BI scripts/mq98_support.py FRAME OUTPUT.json
The full-attribute and identity levels are oracle diagnostics only.
"""
from collections import Counter, defaultdict
from itertools import groupby
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from mq97_bounds import decide
from mq97_input import digest, held, require, write
from mq98_extract import TASKS, PLAN, frames, ROOT

DETAILS = "1b4e29e2888c3c81125c025fcc2afe3e1f525360dfbe11171cb49f2119020e16"
LEVELS = ("none", "shape", "visible", "oracle_attrs", "identity")


def ranges(x, y):
    _, _, _, _, ks, shape, visible = x
    yield range(len(ks))
    yield shape
    yield visible
    yield y[2]
    yield [y[0]]


def properties(x, y, ids, sides):
    task, d, chain, pool, ks, _, _ = x
    require(y[0] in ids and ids and list(ids) == sorted(set(ids)), "domain")
    lo, hi = ks[ids[0]], ks[ids[-1]]
    possible = {ks[i] for i in ids}
    values = possible if task == "count" else {int(k > 0) for k in possible}
    result = decide(pool, (sides[i] for i in ids), task)
    resolved = lo == hi if task == "count" else bool(lo) == bool(hi)
    require(result.chain and result.low == lo and result.high == hi and y[1] in values and
            resolved == (result.status == "resolved") == (len(values) == 1), "interval")
    require(not resolved or result.value == y[1], "unsafe stop")
    return dict(resolved=resolved, ambiguous=not resolved, single_anchor=len(ids) == 1,
                multiple_but_fixed=resolved and len(ids) > 1,
                count_ambiguous_exist_fixed=(lo != hi and bool(lo) == bool(hi)),
                possible_counts=len(possible), possible_answers=len(values),
                more_than_two=len(values) > 2, more_than_four=len(values) > 4,
                anchors=len(ids), bits=(len(values)-1).bit_length())


class Panel:
    def __init__(self):
        self.n = 0
        self.total, self.support, self.macro = Counter(), Counter(), Counter()
        self.mixed = 0

    def add(self, rows):
        self.n += 1
        stats = Counter()
        for row in rows:
            stats.update(row)
        self.total["rows"] += len(rows)
        self.total.update(stats)
        self.support.update(k for k, v in stats.items() if v)
        self.macro.update({k: v/len(rows) for k, v in stats.items()})
        self.mixed += 0 < stats["resolved"] < len(rows)

    def report(self):
        return dict(images=self.n, totals=dict(self.total), mixed_images=self.mixed,
                    support={k: self.support[k] for k in self.macro},
                    macro={k: round(v/self.n, 9) for k, v in self.macro.items()})


def audit(rows):
    panels = [defaultdict(Panel), defaultdict(Panel)]
    cross = [Counter(), Counter()]
    for im, batch in groupby(rows, lambda row: row[0][0]):
        h = int(held(im))
        local, pair = defaultdict(list), defaultdict(dict)
        group = set()
        for (img, idx, text, new), x, y in batch:
            require(im == img and text not in group, "unexpected duplicate or image")
            group.add(text)
            task, d, chain, pool, ks, _, visible = x
            sides = [pool[:k] for k in ks]
            for level, ids in zip(LEVELS, ranges(x, y)):
                info = properties(x, y, ids, sides)
                local[task+"/"+level].append(info)
                if level != "visible":
                    continue
                target = y[1]
                full = len(pool) if task == "count" else int(bool(pool))
                info.update(empty_pool=not pool, unchanged=target == full, response_zero=target == 0,
                            pool_size=len(pool))
                info["answer_"+str(target)] = 1
                for tag in [("chain" if chain else "direct"), "direction_"+d,
                            ("new" if new else "seen"), "y"+str(target)]:
                    local[task+"/"+tag].append(info)
                if new:
                    local[task+("/chain_new" if chain else "/direct_new")].append(info)
                identity = (d, tuple(pool), tuple(visible))
                pair[identity][task] = info["resolved"]
        for k, items in local.items():
            for tag in {tag for a in items for tag in a if tag.startswith("answer_")}:
                for a in items:
                    a.setdefault(tag, 0)
            panels[h][k].add(items)
        both = [p for p in pair.values() if len(p) == 2]
        cross[h]["both_tasks_images"] += all(k+"/visible" in local for k in TASKS)
        cross[h]["identical_state_images"] += int(bool(both))
        cross[h]["identical_states"] += len(both)
        cross[h]["exist_only_resolved_images"] += any(p["exist"] and not p["count"] for p in both)
    return {k: dict(panels={key: p.report() for key, p in panels[h].items()}, cross=dict(cross[h]))
            for h, k in enumerate(("fit", "hold"))}


def run(frame, out):
    require(digest(ROOT/"mq98_policy/details.md") == DETAILS and not out.exists(), "preflight")
    result = audit(frames(frame))
    for t in TASKS:
        v = result["hold"]["panels"][t+"/visible"]
        print(t, v["totals"]["rows"], v["images"], v["mixed_images"], v["macro"]["resolved"])
    result.update(plan=PLAN, details=DETAILS)
    write(out, result)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
