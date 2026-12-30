"""Reconstruct the MQ32 held pairs and seal a training-only reverse retrieval audit.

python -B scripts/mq154_pairs.py HAKE HALPE MQ38_RUN MQ57_METADATA HICO_CACHE NEW
Inputs are versioned local training metadata. Model requests contain no boxes.
"""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
from pathlib import Path

from mq8_data import digest, dump
from mq23_join import PINS, iou, match, valid, training
from mq32_hake import family, first_pair, load_data, examples
from mq32_subject import intersect
from mq44_actors import ROWS
from mq57_panel import REPO, REV
from mq60_panel import META
from mq77_inputs import load
from mq77_policy import require

PLAN = Path(__file__).resolve().parents[1]/"reports/mq154_identity/protocol.md"
PIN = "97170b4e883dae7bcf20279802f3a5302a60ae210a3cffdea6ab843d6e13f358"


def eligibility(records, size, people):
    groups = defaultdict(set)
    for person, obj in records:
        if not (valid(obj, *size) and valid(person, *size)):
            return "invalid"
        found = match(person, size, people)
        if isinstance(found, str):
            return "owner_unclear"
        groups[found["box"]].add(obj)
    for boxes in groups.values():
        if any(iou(x, y) < .5 for x, y in combinations(boxes, 2)):
            return "multiple"
    for a, b in combinations(groups.values(), 2):
        if any(intersect(x, y) for x in a for y in b):
            return "shared_or_overlap"
    return "eligible"


def select(data, proxy):
    people, hoi, raw = data
    grouped = defaultdict(list)
    flow = defaultdict(Counter)
    for kind, noun, name, size, obj, _, owner in examples(data, 0, flow):
        if kind == "held":
            grouped[name, size, noun].append((obj, owner))
    attrition, cohort = Counter(), []
    for key, options in sorted(grouped.items()):
        pair = first_pair(options)
        if not pair:
            continue
        name, size, noun = key
        records = []
        for item in raw[name]["labels"]:
            n, v = hoi[item["hoi_id"]]
            if n == noun and family(n, v) == "held":
                require((item["width"], item["height"]) == size, "inconsistent shape")
                records.append((tuple(item["human_bbox"]), tuple(item["object_bbox"])))
        reason = eligibility(sorted(set(records)), size, people[name, size])
        attrition[reason] += 1
        if reason == "eligible":
            actors = sorted(person for _, person in pair)
            objects = sorted(obj for obj, _ in pair)
            target = [next(obj for obj, p in pair if p == person) for person in actors]
            support = sum((key, person, obj) in proxy for obj, person in pair)
            cohort.append(dict(file=name, size=size, noun=noun, people=actors,
                               pool=objects, target=target, proxies=support))
    require(sum(attrition.values()) == 406, "MQ32 population")
    return cohort, attrition


def sample(rows, files):
    selected, seen = [], set()
    def priority(i):
        r = rows[i]
        return sha256(f"20261230|{r['file']}|{r['noun']}".encode()).digest()
    for i in sorted(range(len(rows)), key=priority):
        row = rows[i]
        f = files.get(row["file"])
        if not f or f["lfs"]["sha256"] in seen:
            continue
        require(f["lfs"]["size"] == f["size"], "LFS size")
        seen.add(f["lfs"]["sha256"])
        selected.append(dict(index=i, path=f["rfilename"], sha=f["lfs"]["sha256"],
                             bytes=f["size"], size=row["size"], noun=row["noun"]))
        if len(selected) == 48:
            break
    return selected


def run(hake, halpe, prior, metadata, cache, out):
    require(digest(PLAN) == PIN, "protocol")
    refs = load(prior/"main_rows.json", ROWS["main"])
    proxy = {((r["photo"], tuple(r["size"]), r["name"]), tuple(r["box"]), tuple(r["obj"]))
             for r in refs}
    cohort, reason = select(load_data(hake, halpe), proxy)
    hub = load(metadata, META)
    require(hub["sha"] == REV and hub["id"] == REPO and not hub["gated"], "revision")
    files = {training(Path(f["rfilename"]).name): f for f in hub["siblings"]
             if f["rfilename"].endswith(".jpg")}
    require(len(files) == sum(f["rfilename"].endswith(".jpg") for f in hub["siblings"])
            == 38118, "train manifest")
    requested = sample(cohort, files)
    missing = [r for r in requested if not (cache/Path(r["path"]).name).exists()]
    stats = dict(flow=reason, n=len(cohort), photos=len({r["file"] for r in cohort}),
                 nouns=Counter(r["noun"] for r in cohort),
                 hand_proxies=Counter(r["proxies"] for r in cohort),
                 in_catalog=sum(r["file"] in files for r in cohort), sampled=len(requested),
                 sampled_proxies=Counter(cohort[r["index"]]["proxies"] for r in requested),
                 sampled_nouns=Counter(r["noun"] for r in requested),
                 fetch=len(missing), bytes=sum(r["bytes"] for r in missing))
    out.mkdir()
    payload = {"truth.json": [dict(target=r["target"], proxies=r["proxies"]) for r in cohort],
               "given.json": [{k: r[k] for k in ("file", "noun", "size", "people", "pool")}
                              for r in cohort], "panel.json": requested, "stats.json": stats}
    for key, value in payload.items():
        dump(out/key, value)
    dump(out/"seal.json", dict(plan=PIN, source=PINS, meta=META, proxy=ROWS["main"],
                               code=digest(Path(__file__)), files={k: digest(out/k) for k in payload}))
    print(stats, digest(out/"seal.json"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for field in "hake halpe prior metadata cache out".split():
        cli.add_argument(field, type=Path)
    run(**vars(cli.parse_args()))
