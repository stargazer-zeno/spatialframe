"""Verify MQ154 JPEGs against the public fixed training mirror and old MQ90 photos.

python -B scripts/mq154_images.py PAIRS MQ90_REQUESTS EXISTING_CACHE NEW
May fill missing files of this version only. Writes a separate private request list.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from pathlib import Path

from PIL import Image

from mq8_data import digest, dump
from mq23_join import training
from mq57_fetch import fetch
from mq57_panel import REV
from mq77_inputs import load, seal
from mq77_policy import require
from mq90_detect import requests as previous
from mq142_cross import identify, check_pair
from mq154_pairs import PLAN, PIN

PAIRS = "736e8bfdc665f5d698137d507bb137bcf27fe1322d8f9da2a8c80d40f4d7f302"


def check_images(panel, cache):
    paths = [cache/training(Path(r["path"]).name) for r in panel]
    require(len(panel) == len(set(paths)) == 48, "panel")
    missing = [r for r, path in zip(panel, paths) if not path.exists()]
    require(sum(r["bytes"] for r in missing) <= 20*1024**2, "budget")
    print("to fetch", len(missing), sum(r["bytes"] for r in missing), flush=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        good = list(pool.map(lambda row: fetch(row, cache), panel))
    summary = Counter()
    views, records = [], []
    for r, path, ok in zip(panel, paths, good):
        if not ok:
            summary["missing_or_sha"] += 1
            continue
        try:
            with Image.open(path) as im:
                valid = (im.format == "JPEG" and list(im.size) == r["size"]
                         and path.stat().st_size == r["bytes"])
                im.load()
        except OSError:
            valid = False
        if not valid:
            summary["bad_jpeg"] += 1
            continue
        summary["ready"] += 1
        records.append(identify(path, r["sha"], {}))
        views.append(dict(file=path.name, sha=r["sha"], size=r["size"], noun=r["noun"]))
    return summary, views, records


def compare(a, b):
    return (a["sha"] == b["sha"], a["pixel"] == b["pixel"], check_pair(a, b))


def run(pairs, prior, cache, out):
    require(digest(PLAN) == PIN and seal(pairs, PAIRS)["plan"] == PIN, "plan")
    require(cache.name == "HICO-train-"+REV and cache.is_dir(), "version")
    old = [identify(cache/r["file"], r["sha"], {}) for r in previous(prior)]
    panel = load(pairs/"panel.json")
    counts, views, rows = check_images(panel, cache)
    for i, key in enumerate(("bytes", "pixels", "including_near")):
        counts["old_"+key] = sum(any(compare(a, b)[i] for b in old) for a in rows)
        counts["internal_pairs_"+key] = sum(compare(a, b)[i] for a, b in combinations(rows, 2))
    require(len(panel) == counts["ready"]+counts["missing_or_sha"]+counts["bad_jpeg"], "coverage")
    out.mkdir()
    dump(out/"inputs.json", views)
    dump(out/"seal.json", dict(plan=PIN, pairs=PAIRS, old=digest(prior), coverage=counts,
                               code=digest(Path(__file__)), files={"inputs.json": digest(out/"inputs.json")}))
    print(counts, digest(out/"seal.json"), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for field in "pairs prior cache out".split():
        cli.add_argument(field, type=Path)
    run(**vars(cli.parse_args()))
