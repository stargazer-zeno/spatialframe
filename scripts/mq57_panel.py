"""Select a balanced HICO training panel from MQ23/24 and pinned image metadata.

python -B scripts/mq57_panel.py MQ23 MQ24_INPUT HICO_META NEW
Private output retains join indices. Public counts omit all per-image rows.
"""
import argparse
import csv
from collections import defaultdict, Counter
from hashlib import sha256
import re
from pathlib import Path
from mq8_data import digest, checked, dump, IMAGES
from mq16_fit import require, load
from mq23_join import training, iou
from mq24_data import SEALS, load as inputs

REV = "5b60c44194ef54520bf1a145cfe8af4641607f67"
REPO = "chelsielei/hico_train2015_split"
BANK = "908183a4ecdc38bb4cbb0f40b6401f62befe6ffab18178ecdfc1f4ee325d88dc"
DEDUP = "bdf9a6abb6c9bf078afaa3607b6d29324bac0e0090abfb54bf61d6c582e661df"
CELLS = ((0, 0), (0, 1), (1, 0), (1, 1))


def assign(rows):
    """One globally distinct photo per noun and cell using augmenting paths."""
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        groups[r["name"], r["target"], r["side"] ^ r["target"]].append(i)
    names = sorted({r["name"] for r in rows})
    use = [s for s in names if all(groups[s, t, h] for t, h in CELLS)]
    keys = [(s, t, h) for s in use for t, h in CELLS]
    def priority(i):
        r = rows[i]
        return sha256(f"20261226:{r['photo']}:{r['person']}:{r['name']}".encode()).digest()
    for k in keys:
        groups[k].sort(key=priority)
    taken, winners = {}, {}
    def match(k, seen):
        for i in groups[k]:
            name = rows[i]["photo"]
            if name in seen:
                continue
            seen.add(name)
            if name not in taken or match(taken[name], seen):
                taken[name], winners[k] = k, i
                return True
        return False
    for key in sorted(keys, key=lambda k: (len(groups[k]), k)):
        require(match(key, set()), "global photo conflict, stop")
    return [winners[k] for k in keys]


def mirror():
    path = IMAGES/"dedup_decisions.csv"
    require(digest(path) == DEDUP, "dedup version")
    with path.open() as f:
        return list(csv.DictReader(f))


def run(old, bank, meta, out):
    require(__debug__ and digest(bank/"seal.json") == BANK and
            digest(old/"main/seal.json") == SEALS["main"], "archive")
    rows = inputs(bank, "main")
    people = {p["person"]: p for p in checked(old/"main", "people.jsonl", "seal.json")}
    links = checked(old/"main", "links.jsonl", "seal.json")
    for r, l in zip(rows, links, strict=True):
        p = people[r["person"]]
        require(r["photo"] == p["photo"] and r["person"] == l["pose"] and
                [a["wrist"] for a in r["arms"]] == p["points"] and
                r["target"] == p["left"] ^ l["side"] and r["side"] == l["side"] and
                r["obj"] == l["obj"] and r["name"] == l["name"] and
                iou(l["human"], p["box"]) == l["iou"] >= .5, "join")
    selected = assign(rows)
    hub = load(meta)
    require(hub["sha"] == REV and hub["id"] == REPO and not hub["gated"], "public revision")
    items = [x for x in hub["siblings"] if x["rfilename"] != ".gitattributes"]
    files = {training(Path(x["rfilename"]).name): x for x in items}
    require(len(files) == len(items) == 38118, "mirror size")
    other = mirror()
    hashes = {r["sha256"] for r in other}
    records = []
    for i in selected:
        r = rows[i]
        f = files[r["photo"]]
        sha = f["lfs"]["sha256"]
        require(re.fullmatch(r"part[0-9]{2}/HICO_train2015_[0-9]{8}\.jpg", f["rfilename"])
                and re.fullmatch("[a-f0-9]{64}", sha) and f["size"] == f["lfs"]["size"], "lfs")
        records.append(dict(index=i, path=f["rfilename"], sha=sha, bytes=f["size"],
                            name=r["name"], size=r["size"], person=links[i]["human"],
                            points=[a["wrist"] for a in r["arms"]], obj=r["obj"]))
    match = sum(r["sha"] in hashes for r in records)
    count = Counter(r["name"] for r in records)
    summary = dict(source_rows=len(rows), source_names=len(set(r["name"] for r in rows)),
                   source_photos=len(set(r["photo"] for r in rows)), chosen=len(records),
                   nouns=len(count), familiar=sum(rows[i]["flags"]["familiar"] for i in selected),
                   low_iou=sum(links[i]["iou"] < .75 for i in selected),
                   mirror_rows=len(other), unknown=sum(r["upstream_source"] == "unknown" for r in other),
                   exact_overlap=match, mirror_revision=REV, size=sum(r["bytes"] for r in records))
    print(summary)
    require(records and set(count.values()) == {4} and not match and
            len({r["sha"] for r in records}) == len(records), "balance or duplication")
    out.mkdir()
    dump(out/"rows.json", records)
    dump(out/"coverage.json", summary)
    dump(out/"seal.json", dict(rows=digest(out/"rows.json"), meta=digest(meta),
                               code=digest(Path(__file__)), bank=BANK))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("old", "bank", "meta", "out"):
        parser.add_argument(k, type=Path)
    run(**vars(parser.parse_args()))
