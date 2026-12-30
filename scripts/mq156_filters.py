"""Trace rejected MQ38 same-side order disagreements to MQ154 filters.

python -B scripts/mq156_filters.py MQ38_RUN HAKE HALPE RECOUNT NEW_JSON
Post-hoc counts only. No rejected record is promoted to an eligible pair.
"""
import argparse
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

from mq8_data import dump
from mq32_hake import examples, load_data
from mq44_actors import ROWS
from mq77_inputs import load
from mq77_policy import require
from mq156_pairs import check_group, filter_pair, index
from mq156_recount import check

PIN = "21001926cc03b66087bcdfa7aabbc094037518c6d9ba1ceb7f5d3b6e96fd3075"


def summarize(pairs):
    stats = Counter()
    for a, b in pairs:
        order, near = check(a, b)
        stats["n"] += 1
        stats["reverse"] += int(order == "reverse")
        stats["not_both_nearest"] += int(not near)
        stats["both_disagree"] += int(order != "direct" and not near)
    return stats


def run(prior, hake, halpe, recount, out):
    expected = load(recount, PIN)["before"]["same"]
    _, groups = index(load(prior/"main_rows.json", ROWS["main"]))
    data = load_data(hake, halpe)
    people, hoi, raw = data
    links = defaultdict(set)
    for kind, noun, file, size, obj, _, actor in examples(data, 0, defaultdict(Counter)):
        if kind == "held":
            links[file, size, noun].add((actor, obj))
    counts = defaultdict(list)
    for group, rows in groups.items():
        if len(rows) < 2:
            continue
        reason = check_group(group, raw, people, hoi, 0)
        for a, b in combinations(rows, 2):
            if a["side"] != b["side"] or a["person"] == b["person"] or a["box"] == b["box"]:
                continue
            why = filter_pair(a, b, links[group], reason)
            counts[why].append((a, b))
    results = {name: summarize(pairs) for name, pairs in counts.items()}
    totals = sum(results.values(), Counter())
    require(totals["n"] == expected["pairs"] and totals["reverse"] == expected["order"]["reverse"]
            and all(totals[k] == expected[k] for k in ("both_disagree", "not_both_nearest")), "counts")
    dump(out, results)
    for name, row in results.items():
        print(name, dict(row))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for field in "prior hake halpe recount out".split():
        cli.add_argument(field, type=Path)
    run(**vars(cli.parse_args()))
