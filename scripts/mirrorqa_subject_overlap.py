"""Post-hoc duplicate sensitivity for MQ32. No extra model or threshold fitting.

python -B scripts/mirrorqa_subject_overlap.py HAKE_DIR HALPE_DIR NEW.json
Count one query per image, noun and action family. Require all same-category
rectangles to overlap each other, and report excluded and conflicting groups.
"""
import argparse
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

from mq8_data import dump
from mq23_join import iou, valid
from mq32_hake import examples, load_data, predict, summarize
from mq32_subject import OBJECTS
from mirrorqa_subject_scope import inventory


def minimum(boxes):
    return min((iou(a, b) for a, b in combinations(boxes, 2)), default=1.)


def group(data):
    _, hoi, images = data
    groups = defaultdict(list)
    for kind, noun, name, size, obj, people, answer in examples(data, 0, defaultdict(Counter)):
        groups[kind, noun, name, size].append((people, answer))
    for (kind, noun, name, size), rows in groups.items():
        boxes = inventory(hoi, images[name]["labels"])[noun]
        targets = {t for _, t in rows}
        if not boxes or not all(valid(b, *size) for b in boxes):
            yield kind, noun, name, -1., None
            continue
        representative = tuple(sum(v)/len(v) for v in zip(*sorted(boxes)))
        yield kind, noun, name, minimum(boxes), (
            (noun, name, size, representative, next(iter(targets)),
             predict(rows[0][0], size, representative)) if len(targets) == 1 else None)


def run(hake, halpe, out):
    groups = list(group(load_data(hake, halpe)))
    summary = {}
    for threshold in (1., .7, .5):
        stats = defaultdict(Counter)
        kept = defaultdict(list)
        for kind, noun, _, score, row in groups:
            cohorts = [kind]
            if kind == "held" and noun in set(OBJECTS.values())-{"bag"}:
                cohorts.append("related")
            for key in cohorts:
                stats[key]["groups"] += 1
                if score < 0:
                    stats[key]["invalid"] += 1
                elif score < threshold:
                    stats[key]["dispersed"] += 1
                elif not row:
                    stats[key]["conflict"] += 1
                else:
                    kept[key].append(row)
        summary[str(threshold)] = {k: dict(flow=v, result=summarize(kept[k])) for k, v in stats.items()}
    dump(out, summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("hake", "halpe", "out"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
