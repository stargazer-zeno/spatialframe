"""Apply the archived warm router to answer-free upstream features, without fitting or grading.

Usage: python scripts/predict_frozen_native_router.py INPUT.json OUTPUT.json
INPUT contains seed, adapter_sha256 and rows. Each row holds original question, options,
id, source_group and the corresponding frozen enhanced Agent features and four path choices.
This entrypoint begins after visual observation and SFT scoring. OUTPUT binds both hashes.
"""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from eval_native_gain_gate import immutable
from native_warm_router import METHODS, answers, design
from native_chain_scores import SEEDS, check, load


def predict(packet, root):
    seed = packet["seed"]
    check(type(seed) is int and seed in SEEDS, "Unknown SFT seed")
    release = root / "native_warm_router_v1"
    expected = load(root / "native_joint_evidence_v1/study_freeze.json")["assets"]["adapters"][str(seed)]
    check(packet["adapter_sha256"] == expected, "Upstream adapter identity mismatch")
    data = gzip.decompress((release / f"heads_{seed}.json.gz").read_bytes())
    weight_hash = hashlib.sha256(data).hexdigest()
    check(weight_hash == load(release / "resources.json")["heads"][str(seed)], "Wrong archived heads")
    heads = json.loads(data)
    rows = packet["rows"]
    check(rows and len({r["id"] for r in rows}) == len(rows), "Empty or duplicate question identities")
    for row in rows:
        n = len(row["options"])
        check(n in (2, 4) and all(isinstance(v,str) and v.strip() for v in
              [row["id"], row["question"], row["source_group"], *row["options"]]), "Invalid item")
        check(all(type(row[k]) is int and 0 <= row[k] < n for k in
                  ("agent", "single", "direct", "visual")), "Answer path outside original options")
        check(type(row["matched"]) is bool and type(row["available"]) is bool and
              row["side"] in (None, "left", "right"), "Invalid public observation state")
        for field, shape in [("base_logits", (n,)), ("features", (n, 22))]:
            array = np.asarray(row[field],dtype=float)
            check(array.shape == shape and np.isfinite(array).all(), "Invalid upstream "+field)
    x, arms = design(rows, rows)
    output = {method: answers(x, arms, np.asarray(heads[method])) for method in METHODS}
    return dict(seed=seed, adapter_sha256=expected, head_sha256=weight_hash, rows=[
        dict(id=r["id"], source_group=r["source_group"], parent=r["agent"],
             **{method:int(a[i]) for method,a in output.items()}) for i,r in enumerate(rows)])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("packet",type=Path)
    cli.add_argument("output",type=Path)
    args = cli.parse_args()
    raw = args.packet.read_bytes()
    result = predict(json.loads(raw), Path(__file__).resolve().parents[1]/"reports")
    immutable(args.output, dict(result, packet_sha256=hashlib.sha256(raw).hexdigest()))
