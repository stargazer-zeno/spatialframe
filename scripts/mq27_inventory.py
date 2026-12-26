"""Inventory the exposure of the existing MirrorQA training hand sources.

Usage: python -B scripts/mq27_inventory.py INPUTS96 MQ8 MQ16 NEW.json.
Reads earlier input manifests and prompt tokens, never the answer file.
"""
import argparse
from pathlib import Path
import re

from mq8_data import DATA, read, digest, dump
from mq16_fit import require, load
from mq27_kit import lexical
from mq27_views import plan


def inventory(previous, jobs, mask, questions, sources):
    eligible = [r for r in questions if len(r["options"]) == 2 and
                re.match(r"^which hand\b", r["question"].strip(), re.I)]
    by_id = {v["id"]: v for v in sources}
    items = {v["id"]: v for v in eligible}
    require(len(items) == len(eligible), "training IDs")
    for record in previous+jobs:
        key = record["id"]
        require(key in items and by_id[key]["image_sha256"] == record["sha"], "image mismatch")

    def keys(seq, field):
        return {(by_id[r["id"]][field] if field != "question" else items[r["id"]][field])
                for r in seq}

    groups = dict(all=eligible, prior=previous, mq8=jobs,
                  overlap=[r for r, use in zip(jobs, mask) if use])
    out = {}
    for name in ("id", "source_group", "image_sha256", "question"):
        sets = {k: keys(seq, name) for k, seq in groups.items()}
        out[name] = dict(**{k: len(s) for k, s in sets.items()},
                         prior_and_mq8=len(sets["prior"] & sets["mq8"]),
                         unseen=len(sets["all"] - sets["prior"] - sets["mq8"]))
    return out


def run(prior, archive, source, out):
    jobs, mask = plan(source, archive)
    paths = [DATA/"train_inputs.jsonl", DATA/"sources.jsonl", prior]
    require([digest(p) for p in paths] == load(archive/"inputs.seal.json")["upstream"], "prior sources")
    summary = inventory(load(prior)["selected"], jobs, mask, read(paths[0]), read(paths[1]))
    dump(out, dict(coverage=summary, lexical=lexical(source/"plan"), script=digest(Path(__file__))))
    print(summary)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("prior", "archive", "source", "out"):
        cli.add_argument(name, type=Path)
    run(**vars(cli.parse_args()))
