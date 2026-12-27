"""MQ87: match distinct public training photos across the two binary factors.

python -B scripts/mq87_select.py MQ57 MQ74 HAKE HALPE NEW
Writes a private pool with pinned human boxes. Do not pass this to the VLM.
"""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

from mq8_data import digest, dump
from mq23_join import interactions, training
from mq38_source import read
from mq57_panel import REPO, REV, mirror
from mq60_panel import META
from mq77_inputs import load
from mq77_policy import require

ROWS = "470fe9e8abc99c6d53410185d968eb74c0ad835988487fff718830ae58e11253"
FP = "f90c05b6c4df20f39e8e226bb4a0bfaca6b1b98cf1c222e597791c9564be1145"
PLAN = "5d78376e57015e5888e35f15f4bbc668d9707310d01d7b95d03e81f3da70b7af"
PROTOCOL = Path(__file__).resolve().parents[1]/"reports/mq87_crossed/protocol.md"
SEED = 20261227


def cell(r):
    return 2*(r["y"] ^ r["h"])+r["h"]


def shuffle(r):
    return sha256(f"{SEED}:shuffle:{r['sha']}".encode()).hexdigest()


def priority(r):
    return sha256(f"{SEED}:select:{r['sha']}:{r['person']}:{r['noun']}".encode()).hexdigest()


def match(pool, excluded=()):
    choices = defaultdict(list)
    for r in pool:
        choices[r["noun"], cell(r)].append(r)
    names = sorted({n for n, _ in choices if all((n, j) in choices for j in range(4))})
    keys = [(n, j) for n in names for j in range(4)]
    for k in keys:
        choices[k] = sorted((r for r in choices[k] if r["sha"] not in excluded), key=priority)
    taken, result = {}, {}

    def assign(k, seen):
        for r in choices[k]:
            p = r["sha"]
            if p in seen:
                continue
            seen.add(p)
            if p not in taken or assign(taken[p], seen):
                taken[p], result[k] = k, r
                return True
        return False

    for key in sorted(keys, key=lambda k: (len({r["sha"] for r in choices[k]}), k)):
        require(assign(key, set()), "lost a complete group")
    return sorted(result.values(), key=shuffle)


def run(first, archive, hake, halpe, out):
    require(digest(PROTOCOL) == PLAN, "plan")
    registry = load(archive/"final/rows.json", ROWS)
    hub = load(first/"hico_meta.json", META)
    require(hub["id"] == REPO and hub["sha"] == REV and
            not any(hub[k] for k in ("private", "disabled", "gated")), "mirror")
    files = {training(Path(r["rfilename"]).name): r for r in hub["siblings"]
             if r["rfilename"].endswith(".jpg")}
    require(len(files) == 38118, "source")
    prior = load(archive/"fingerprints.json", FP)["rows"]
    exclude = {r["sha"] for r in prior} | {r["sha256"] for r in mirror()}
    require(len(prior) == 963 and len(registry) == 4657, "archives")
    people, labels, examples = read(hake, halpe)
    links = ((name, t) for name, im in examples.items()
             for t in interactions(im["labels"], labels, people.get(name, []), Counter()))
    pool = []
    for row, (name, t) in zip(registry, links, strict=True):
        pose, f = t["pose"], files[name]
        require(row["person"] == pose["person"] and row["noun"] == t["name"] and
                row["y"] == t["side"] and row["wrists"] == pose["points"] and
                row["sha"] == f["lfs"]["sha256"] and f["size"] == f["lfs"]["size"], "join")
        if row["strict"] and row["new"] and not row["shared"]:
            left, right = row["wrists"]
            require(row["sha"] not in exclude and row["h"] == int(left[0] > right[0]) and
                    row["count"] == 1 and t["iou"] >= .75 and row["wrist"] == "both" and
                    abs(left[0]-right[0]) >= .035*pose["size"][0], "filters")
            pool.append(dict(row, human=t["human"], size=pose["size"], path=f["rfilename"],
                             bytes=f["size"]))
    selected = match(pool)
    require(len(pool) == 1953 and len(selected) == len({r["sha"] for r in selected}) == 68, "size")
    out.mkdir()
    dump(out/"pool.json", pool)
    dump(out/"initial.json", selected)
    summary = dict(plan=PLAN, source=ROWS, pool=digest(out/"pool.json"), initial=digest(out/"initial.json"),
                   unique=len({r["sha"] for r in pool}), bytes=sum(r["bytes"] for r in selected),
                   seed=SEED, pairs=len(selected), revision=REV, archive=META, reference=FP)
    dump(out/"selection.json", summary)
    print(out.resolve(), summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("paths", nargs=5, type=Path)
    run(*p.parse_args().paths)
