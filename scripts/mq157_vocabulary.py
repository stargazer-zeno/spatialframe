"""Audit Open Images holds vocabulary against MQ156 aggregate noun counts.

python -BI scripts/mq157_vocabulary.py DIRECTORY NEW_JSON
Reads three pinned vocabulary CSVs and the tracked MQ156 summary, never image rows.
"""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
from pathlib import Path


TRIPLES = "oidv6-relationship-triplets.csv"
LABELS = "oidv7-class-descriptions-boxable.csv"
RELATIONS = "oidv6-relationships-description.csv"
HASHES = {
    TRIPLES: "c53e939aef2b72512026ab2d944b9356481c08e647a4086f00b17237d558d38e",
    LABELS: "1839e0e7e84130ae281f7f67413768601b031581c0c42e7fc17527b8e2a99aa9",
    RELATIONS: "4d8f08fab37e61097334a627da497d45ba8d15ec8f1b0eb69e91767b70fb37f3",
}
BASE = Path(__file__).resolve().parents[1] / "reports/mq156_support/summary.json"


def read(folder, key):
    path = folder / key
    if not path.is_file() or path.stat().st_size > 200000:
        raise ValueError(f"expected small vocabulary file: {key}")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != HASHES[key]:
        raise ValueError(f"unexpected vocabulary version: {key}")
    return list(csv.reader(io.StringIO(data.decode("utf-8-sig"))))


def norm(s):
    return s.replace("_", " ").casefold()


def held(triples, labels):
    by_target = defaultdict(set)
    for a, b, verb in triples:
        if verb != "holds":
            continue
        actor, target = labels[a], norm(labels[b])
        if actor in by_target[target]:
            raise ValueError("duplicate or ambiguous relation")
        by_target[target].add(actor)
    return dict(by_target)


def compare(nouns, by_target):
    exact = sorted(n for n in nouns if norm(n) in by_target)
    return {
        "distinct_names": len(nouns),
        "hico_pairs": sum(nouns.values()),
        "exact": exact,
        "hico_pairs_with_matching_name": sum(nouns[n] for n in exact),
        "across_all_four_subject_labels": sorted(n for n in exact if len(by_target[norm(n)]) == 4),
        "no_exact_match": sorted(set(nouns) - set(exact)),
    }


def audit(folder):
    labels, triples = read(folder, LABELS), read(folder, TRIPLES)
    relations = dict(read(folder, RELATIONS))
    if (labels[0] != ["LabelName", "DisplayName"] or
            triples[0] != ["LabelName1", "LabelName2", "RelationshipLabel"] or
            relations.get("holds") != "holds"):
        raise ValueError("schema change")
    targets = held(triples[1:], dict(labels[1:]))
    actors = Counter(a for group in targets.values() for a in group)
    if set(actors) != {"Man", "Woman", "Boy", "Girl"}:
        raise ValueError("unexpected subject vocabulary")
    raw = BASE.read_bytes()
    previous = json.loads(raw)
    return {
        "metadata_only": True, "open_images_instance_counts": None,
        "csv_sha256": HASHES, "mq156_sha256": hashlib.sha256(raw).hexdigest(),
        "all_triplet_types": len(triples) - 1,
        "holds_types": sum(actors.values()), "types_by_subject": actors,
        "distinct_targets": len(targets),
        "target_counts_by_number_of_subject_labels": Counter(map(len, targets.values())),
        "first_pairs": compare(previous["primary"]["all"]["all"]["nouns"], targets),
        "same_side_pairs": compare(previous["census"]["strict"]["same"]["nouns"], targets),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("new_json", type=Path)
    args = parser.parse_args()
    result = audit(args.directory)
    with args.new_json.open("x", encoding="utf-8") as f:
        print(json.dumps(result, indent=2, sort_keys=True), file=f)
