"""Audit P0 single-window ranking and tabulate Yes/No signs post hoc.

Run mq11_check.py P0 SINGLE RANKING_JSON OUTPUT_JSON after mq11_read.py.
The sign diagnostic never modifies the ranking, prompt or stopping rule.
"""
import argparse
from collections import defaultdict
from pathlib import Path
import json
from math import isfinite

from mq8_data import checked, digest, dump


def signs(pairs):
    """Input per frame is a list of (target margin, other margin) pairs."""
    rows = [q for frame in pairs.values() for q in frame]
    return dict(
        questions=len(rows),
        both_no=sum(max(q) < 0 for q in rows),
        both_yes=sum(min(q) > 0 for q in rows),
        reverse=sum(x < 0 < y for x, y in rows),
        zero=sum(0 in q for q in rows),
        target_only_yes=sum(y < 0 < x for x, y in rows),
        frames=len(pairs),
        all_target_only_yes=sum(all(y < 0 < x for x, y in frame) for frame in pairs.values()),
    )


def audit(root, run, ranking):
    truth = checked(root/"sample", "labels.jsonl", "seal.json")
    jobs = checked(run/"plan", "jobs.jsonl", "seal.json")
    results = {}
    for name, expected in ranking["models"].items():
        out = run/"gpu"/name
        assert digest(out/"config.json") == json.loads((out/"seal.json").read_bytes())["files"]["config.json"]
        cfg = json.loads((out/"config.json").read_bytes())
        assert cfg["labels"] == ["Yes", "No"] and cfg["jobs"] == digest(run/"plan/jobs.jsonl")
        raw = checked(out, "logits.jsonl", "seal.json")
        assert len(jobs) == len(raw) == 420 and len(truth) == 40
        lookup = {}
        for i, (j, v) in enumerate(zip(jobs, raw)):
            key = (j["condition"], j["kind"], j["id"], j["side"])
            assert key not in lookup and v["index"] == i
            yes, no = v["yn"]
            assert isfinite(yes-no)
            lookup[key] = yes-no
        results[name] = {}
        for mode in ("hands", "neighbor", "wrong"):
            row = {}
            for kind in ("contact", "visible", "action"):
                pairs = defaultdict(list)
                for t in truth:
                    if (t["source"] == "mirror") != (kind == "action"):
                        continue
                    margins = tuple(lookup.pop((mode, kind, t["id"], side))
                                    for side in (t["target"], 1-t["target"]))
                    pairs[t["pair"]].append(margins)
                assert len(pairs) == (10 if kind == "action" else 15)
                assert all(len(v) == (1 if kind == "action" else 2) for v in pairs.values())
                ref = expected[mode]["mirror" if kind == "action" else kind]
                assert sum(x > y for v in pairs.values() for x, y in v) == ref["hit"]
                assert sum(x == y for v in pairs.values() for x, y in v) == ref["ties"]
                if kind != "action":
                    assert sum(all(x > y for x, y in v) for v in pairs.values()) == ref["joint"]
                row[kind] = signs(pairs)
            results[name][mode] = row
        assert not lookup
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "run", "ranking", "output"):
        parser.add_argument(arg, type=Path)
    a = parser.parse_args()
    dump(a.output, audit(a.root, a.run, json.loads(a.ranking.read_bytes())))
