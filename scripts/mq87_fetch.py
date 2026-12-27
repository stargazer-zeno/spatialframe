"""Fetch only MQ87 train images and screen near duplicates before measuring pose.

python -B scripts/mq87_fetch.py SELECTION MQ74 CACHE NEW
Source frames stay in the user cache. New private inputs have no QA labels.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from mq8_data import digest, dump
from mq57_fetch import fetch
from mq74_photos import fingerprint
from mq77_inputs import load
from mq77_policy import require
from mq87_select import PLAN, PROTOCOL, FP, match, shuffle


def conflict(a, b):
    return (a["sha"] == b["sha"] or (a["size"] == b["size"] and a["raw"] == b["raw"])
            or (a["bits"] ^ b["bits"]).bit_count() <= 5)


def screen(selected, cache, prior):
    seen, removed = [], {}
    for r in sorted(selected, key=shuffle):
        sha = r["sha"]
        path = cache/Path(r["path"]).name
        require(path.stat().st_size == r["bytes"], "size")
        f = fingerprint(path, sha, "new", sha, None)
        if f["size"] != r["size"]:
            removed[sha] = "dimensions"
        elif any(conflict(f, q) for q in prior):
            removed[sha] = "previous"
        elif any(conflict(f, q) for q in seen):
            removed[sha] = "panel"
        else:
            seen.append(f)
    return seen, removed


def run(panel, archive, cache, out):
    s = load(panel/"selection.json")
    require(s["plan"] == PLAN == digest(PROTOCOL), "plan")
    pool = load(panel/"pool.json", s["pool"])
    selected = load(panel/"initial.json", s["initial"])
    prior = load(archive/"fingerprints.json", FP)["rows"]
    cache.mkdir(parents=True, exist_ok=True)
    rejected, tried = {}, set()
    while True:
        require(selected == match(pool, rejected) and len(selected) == 68, "selection")
        tried.update(r["sha"] for r in selected)
        require(len(tried) <= 76, "replacement cap")
        print("planned", len(tried), "images, current bytes", sum(r["bytes"] for r in selected), flush=True)
        require(fetch(selected[0], cache), "first file unavailable")
        with ThreadPoolExecutor(max_workers=4) as workers:
            ok = list(workers.map(lambda r: fetch(r, cache), selected))
        print("verified files", sum(ok), flush=True)
        require(all(ok), "unavailable file, retry identical selection")
        prints, missing = screen(selected, cache, prior)
        if not missing:
            break
        rejected.update(missing)
        selected = match(pool, rejected)
    blind, truth = [], []
    for r in selected:
        blind.append(dict(sha=r["sha"], name=r["noun"], size=r["size"], person=r["human"],
                          image=str((cache/Path(r["path"]).name).resolve())))
        truth.append(dict(sha=r["sha"], noun=r["noun"], y=r["y"], h=r["h"], wrists=r["wrists"],
                          person_id=r["person"], evidence_verified=False))
    require(len({r["image"] for r in blind}) == len(prints) == 68, "photos")
    out.mkdir()
    dump(out/"views.json", blind)
    dump(out/"answers.json", truth)
    dump(out/"fingerprints.json", dict(accepted=prints, rejected=rejected))
    dump(out/"seal.json", dict(plan=PLAN, selection=digest(panel/"selection.json"),
         images=len(tried), rejected=len(rejected), bytes=sum(r["bytes"] for r in selected),
         files={p.name: digest(p) for p in out.iterdir()}))
    print("screened", len(prints), "excluded", len(rejected), digest(out/"seal.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("paths", nargs=4, type=Path)
    run(*p.parse_args().paths)
