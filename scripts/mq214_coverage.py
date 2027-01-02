"""Check if the frozen full MirrorQA inputs support same-person question groups.

python -B scripts/mq214_coverage.py MQ139 FULL_INPUTS MQ146_RUN RECEIPT NEW_JSON
Only the frozen inputs, manifest digests and unscored receipt are consulted.
"""
from collections import Counter, defaultdict
from pathlib import Path
import sys

from mq8_data import digest, dump
from mq77_inputs import load, seal
from mq77_policy import require
from mq139_overlap import data
from mq144_budget import DATA, GROUP
from mq145_pairs import VIEWS
from mq146_freeze import read_roster

PLAN = Path(__file__).resolve().parents[1] / "reports/mq214_groups/protocol.md"
PIN = "8aa387104546d193753c621d0079e4060a8f89704131ae2d6de2cd2cbb175e66"
FULL = "1dda06dfc6468c62f315dc6685f8d770d76282094e7c258a810790b64cf43af3"
RECEIPT = "63082babafa3b6f4a52789291d038b9c7dae172a7d8663056bc940282cf64071"


def read_inputs(bank, inputs, run, receipt):
    require(digest(PLAN) == PIN, "protocol")
    snapshot = load(receipt, RECEIPT)["snapshot"]
    require(snapshot["mode"] == "full" and snapshot["sample"] == FULL, "full receipt")
    for stage in ("pose", "observed", "q4", "q8", "iv"):
        # Check the input binding only. Do not open prediction payloads.
        record = load(run / stage / "seal.json", snapshot["stages"][stage])
        require(record["sample"] == FULL, "roster version")
    frozen = read_roster(inputs, FULL, "full")
    links, images = data(bank / "data", DATA)
    require(seal(bank / "group", GROUP)["data"] == DATA, "group version")
    views = load(bank / "group/groups.json")["test"]
    rows = []
    for r, src, v in zip(frozen, links["test"], views, strict=True):
        require(all(r[k] == src[k] for k in ("uid", "key", "family", "sha", "question", "options")),
                "question binding")
        require(r["uid"] == v["uid"] and all(r["groups"][k] == v[k] for k in VIEWS),
                "historical group binding")
        require(r["size"] == images[r["sha"]]["size"], "image dimensions")
        rows.append(dict(**src, **r["groups"], part=r["part"] or "unrouted"))
    return rows


def summarize(rows, key):
    groups = defaultdict(list)
    for row in rows:
        require(isinstance(row[key], str) and row[key].strip(), "missing grouping key")
        groups[row[key]].append(row)
    multi = [g for g in groups.values() if len(g) > 1]
    return dict(unique=len(groups), multi=len(multi), covered=sum(map(len, multi)),
                pairs=sum(len(g)*(len(g)-1)//2 for g in multi),
                distinct_prompts=sum(len({r["question"] for r in g}) > 1 for g in multi),
                distinct_pixels=sum(len({r["pixel"] for r in g}) > 1 for g in multi),
                distinct_routes=sum(len({r["part"] for r in g}) > 1 for g in multi))


def coverage(rows):
    require(len(rows) == len({x["uid"] for x in rows}) and rows, "duplicate or empty roster")
    require(all(x["family"] in {"human2", "animal2", "animal4"} for x in rows), "unknown family")
    humans = [x for x in rows if x["family"] == "human2"]
    keys = ("sha", "pixel", "legacy", "source", *VIEWS, "question")
    by = {k: summarize(humans, k) for k in keys}
    candidates = by["pixel"]
    # Even perfect person identifiers cannot rescue a missing second question.
    review = candidates["multi"] > 0
    return dict(total=len(rows), families=dict(Counter(r["family"] for r in rows)),
                all_images={k: summarize(rows, k) for k in ("sha", "pixel")},
                humans=len(humans), excluded_nonhuman=len(rows)-len(humans),
                excluded_human_singleton=len(humans)-candidates["covered"],
                routes=dict(Counter(r["part"] for r in humans)), human_groups=by,
                same_person_pair_upper_bound=candidates["pairs"],
                status="requires_identity_and_semantic_review" if review else "no_human_image_pairs",
                eligible_groups=None if review else 0, eligible_questions=None if review else 0,
                full_minus_m=None, outcomes_read=False)


if __name__ == "__main__":
    bank, inputs, run, receipt, output = map(Path, sys.argv[1:])
    result = coverage(read_inputs(bank, inputs, run, receipt))
    dump(output, result)
    print(result["status"], result["total"], result["humans"], result["human_groups"]["pixel"])
