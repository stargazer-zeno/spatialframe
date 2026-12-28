"""MQ105 VISOR contact-selection control on previously exposed training observations.

python -B scripts/mq105_contact.py MQ88 MQ89 NEW
Freeze target-specific predictions before building the annotation-defined pairs.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path

from mq8_data import digest, dump
from mq75_data import SEED
from mq77_policy import require
from mq89_extract import archive, recover
from mq89_geometry import HUMAN
from mq89_stats import answers, compare, doubles, questions

OBS = "d29efbdec277faa9ba0c3ed67806e7f717604595dfb45ba6716d2031bafc259f"
PLAN = Path(__file__).resolve().parents[1]/"reports/mq105_probe/protocol.md"


def opposite(rows, ids):
    """Greedy, no re-use of any clip. Only the evaluator sees contact IDs."""
    buckets = defaultdict(lambda: {-1: [], 1: []})
    for i in ids:
        r = rows[i]
        for j in range(2):
            key = (r["person"], r["video"], r["targets"][j]["name"], r["classes"][j],
                   r["order"], r["near"][j], r["horizontal"][j])
            buckets[key][r["gold"][j]].append((i, j))
    used, pairs = set(), []

    def clip(pair):
        row = rows[pair[0]]
        return row["video"], row["clip"]

    for key in sorted(buckets):
        for a in buckets[key][-1]:
            if clip(a) in used:
                continue
            for b in buckets[key][1]:
                if clip(b) != clip(a) and clip(b) not in used:
                    pairs.append((a, b))
                    used.update((clip(a), clip(b)))
                    break
    require(len(used) == 2 * len(pairs), "reused clips")
    return pairs


def run(previous, data, out):
    require(digest(data/"data/seal.json") == OBS, "changed observations")
    obs = recover(data/"data")
    out.mkdir()
    frozen = []
    for i, items in sorted(obs.items()):
        for j, record in enumerate(items):
            pred = answers(record, HUMAN)
            frozen.append([i, j, {key: int(pred[key]) for key in "BVH"}])
    dump(out/"decisions.json", frozen)
    pin = digest(out/"decisions.json")
    rows, stages, _ = archive(previous)
    pred = {(i, j): v for i, j, v in json.loads((out/"decisions.json").read_bytes())}
    ids = stages["clean"]
    require(len(ids) == 6996 and len(obs) == 7597 and len(pred) == len(frozen), "denominators")
    for i, j in pred:
        require(pred[i, j]["B"] == rows[i]["box"][j] and
                obs[i][j]["fallback"] == rows[i]["near"][j], "feature alignment")
    matched = opposite(rows, ids)
    require(len(matched) == 397, "prechecked pair count")
    dump(out/"pairs.json", matched)
    result = dict(seed=SEED, observation_seal=OBS, decisions=pin, protocol=digest(PLAN),
                  code=digest(Path(__file__)), pairs=digest(out/"pairs.json"),
                  paired_videos=len({rows[a[0]]["video"] for a, b in matched}))
    for label, units in (("queries", questions(ids, rows)), ("frames", doubles(ids)),
                         ("opposite", matched)):
        stats = compare(rows, pred, units, ("HB", "HV", "VB"), boot=True)
        result[label] = stats
        print(label, stats["n"], stats["people"], stats["hits"], stats["changes"]["H-B"])
    require(digest(out/"decisions.json") == pin, "changed contact predictions")
    dump(out/"contact.json", result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("paths", type=Path, nargs=3)
    run(*cli.parse_args().paths)
