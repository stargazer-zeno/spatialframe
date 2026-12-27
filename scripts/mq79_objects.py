"""Check the 3DSRBench S3d axis intervention without loading item gold.

python3 -BI scripts/mq79_objects.py NEW_JSON
Only compressed predictions, group metadata and the historical score table.
"""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path

REPORTS = Path(__file__).resolve().parents[1]/"reports"
PINS = {"groups.json.gz": "8c2a002d4c318237fc7dff8c51b833020ff596691a47b559ad97913ea0dc081b",
        "s3d_predictions.jsonl.gz": "63dafcb714a9f4c6ca7261726b0f93fcd7f40f7115b9374cb582c8f8fca91b57",
        "scene.json": "ea25f930ddc9d1542b9981b8a5926fe56bd05bd57b5e7c9da9ed4c9686a4362e"}


def get(name):
    base = REPORTS/("v4_github/data" if name.endswith(".gz") else "v4_s3d_fullscope/scene")
    raw = (base/name).read_bytes()
    if hashlib.sha256(raw).hexdigest() != PINS[name]:
        raise ValueError("version")
    return gzip.decompress(raw) if name.endswith(".gz") else raw


def run(out):
    group = json.loads(get("groups.json.gz"))
    old = json.loads(get("scene.json"))
    rows = {r["uid"]: r["answers"] for r in map(json.loads, get("s3d_predictions.jsonl.gz").splitlines())}
    if len(rows) != 6823:
        raise ValueError("population")
    results = {}
    for kind, n in (("orientation_on_the_left", 347), ("orientation_in_front_of", 340)):
        counts, groups = Counter(), set()
        for uid, rec in rows.items():
            name, subset, cluster, seen = group[uid]
            if name != "3DSRBench" or subset != kind or seen:
                continue
            groups.add(cluster)
            counts["total"] += 1
            a, b, c = (rec[k] for k in ("joint", "camera", "reversed"))
            if a["ranks"] != b["ranks"] or b["ranks"] != c["ranks"]:
                raise ValueError("candidate change")
            if a["answer"] is None:
                if b["answer"] is not None or c["answer"] is not None:
                    raise ValueError("availability")
                counts[a["reason"]] += 1
                continue
            if not a["ranks"] or b["answer"] is None or c["answer"] is None:
                raise ValueError("missing axis")
            counts["common"] += 1
            counts["camera_changes"] += int(a["answer"] != b["answer"])
            counts["reversed_changes"] += int(a["answer"] != c["answer"])
        original = old["3DSRBench/clean/"+kind]
        if not (counts["total"] == original["n"] == n and
                counts["common"] == original["scores"]["joint"]["available"] and
                counts["camera_changes"] == original["delta"]["camera"]["both_valid_changes"]):
            raise ValueError("historical disagreement")
        counts["groups"] = len(groups)
        results[kind] = dict(counts=counts, historical_scores={
            k: original["scores"][k] for k in ("joint", "camera")})
        print(kind, counts)
    with out.open("x") as fp:
        print(json.dumps(results, sort_keys=True, indent=2), file=fp)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    run(**vars(cli.parse_args()))
