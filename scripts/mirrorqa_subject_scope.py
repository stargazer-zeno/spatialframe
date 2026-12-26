"""Post-hoc MQ32 ambiguity check on the primary public-train cohort.

python -B scripts/mirrorqa_subject_scope.py HAKE_DIR HALPE_DIR MQ32_RUN NEW.json
Count distinct HAKE object boxes of the same category over all verbs before
any actor filtering. Compare the frozen rules on the one-box subset.
"""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

from mq8_data import dump
from mq16_fit import require, load
from mq32_hake import examples, load_data, predict, summarize
from mq32_subject import OBJECTS, POLICIES


def inventory(hoi, labels):
    objects = defaultdict(set)
    for r in labels:
        noun = hoi[r["hoi_id"]][0]
        objects[noun].add(tuple(r["object_bbox"]))
    return objects


def check(hake, halpe, run, out):
    ref = load(run/"external.json")["primary"]
    data = load_data(hake, halpe)
    _, hoi, images = data
    flow = {k: Counter() for k in ("held", "board")}
    kept = {k: [] for k in ref["results"]}
    total = Counter()
    support = defaultdict(Counter)
    for kind, noun, name, size, obj, people, answer in examples(data, 0, flow):
        count = len(inventory(hoi, images[name]["labels"])[noun])
        require(count > 0, "missing object")
        keys = [kind]
        if kind == "held" and noun in set(OBJECTS.values())-{"bag"}:
            keys.append("related")
        total.update(keys)
        if count != 1:
            continue
        preds = predict(people, size, obj)
        for key in keys:
            kept[key].append((noun, name, size, obj, answer, preds))
        if kind == "board" or "related" in keys:
            c = support[noun]
            c["n"] += 1
            for m in POLICIES:
                c[m] += int(preds[m] == answer)
    require(flow == ref["flow"] and total == {k: v["n"] for k, v in ref["results"].items()},
            "primary cohort changed")
    stats = {k: summarize(rows) for k, rows in kept.items()}
    dump(out, dict(unique=stats, counts=support, full=total))
    for name, c in stats.items():
        print(name, c["n"], *(c["hits"][m] for m in POLICIES))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("hake", "halpe", "run", "out"):
        p.add_argument(k, type=Path)
    check(**vars(p.parse_args()))
