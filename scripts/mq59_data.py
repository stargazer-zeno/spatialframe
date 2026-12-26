"""Build anonymous MQ59 jobs from the sealed pose archives, without answer access.

python -B scripts/mq59_data.py MQ57 MQ58 NEW
Only jobs.json goes to inference. map.json contains the private identity mapping.
"""
import argparse
from pathlib import Path

from mq8_data import dump, digest
from mq16_fit import require, load
from mq23_transfer import verify
from mq58_pose import ORIGINAL, FIELDS, reflect, reliable, inside, pair

GEO = "1bdf0613c0d3ee6180ba0cc5fa9e2e7bbb6995d675f39d889cb0630ce215e908"
ARMS = ("W", "M", "S", "Z")
PROTOCOL = Path(__file__).resolve().parents[1]/"reports/mq59_weak/protocol.md"


def proposals(a, flip, size):
    good = [reliable(v, size) for v in a]
    if sum(good) != 1:
        return None
    anchor = good.index(True)
    b = reflect(flip, size[0])
    options = {}
    for k, source in (("W", a), ("M", b)):
        wrists = [a[j] if j == anchor else source[j] for j in range(2)]
        options[k] = pair(wrists) if all(inside(v, size) for v in wrists) else None
    return anchor, options


def build(old, prior):
    geo = prior/"geometry"
    verify(geo, {"seal.json": GEO})
    verify(geo, load(geo/"seal.json")["files"])
    verify(old/"pose", {"seal.json": ORIGINAL})
    verify(old/"pose", {"joints.json": load(old/"pose/seal.json")["joints"]})
    rows, flipped = load(geo/"inputs.json"), load(geo/"flipped.json")
    joints, previous = load(old/"pose/joints.json"), load(geo/"map.json")
    require(len(rows) == 112, "panel length")
    jobs, table = [], []
    for i, (r, a, b, m) in enumerate(zip(rows, joints, flipped, previous, strict=True)):
        require(set(r) == set(FIELDS) and r["sha"] == a["sha"] and m["i"] == a["i"] == i, "order")
        info = proposals(a["joints"][9:11], b[9:11], r["size"])
        single = m["refs"]["R"] is None and m["refs"]["U"] is not None
        require(single == bool(info), "single-wrist mask")
        if not info:
            table.append(None)
            continue
        anchor, pairs = info
        refs = {}
        for k in ARMS:
            if k in pairs and pairs[k] is None:
                refs[k] = None
                continue
            if k in pairs:
                left, pts, kind = pairs[k]["left"], pairs[k]["points"], "pair"
            else:
                left = None
                pts = [a["joints"][9+anchor][:2]] if k == "S" else []
                kind = "one" if k == "S" else "none"
            refs[k] = [len(jobs), left]
            jobs.append(dict(r, points=pts, kind=kind, i=i))
        table.append(dict(anchor=anchor, refs=refs))
    require(sum(v is not None for v in table) == 26, "single-wrist count")
    return jobs, table


def run(old, prior, out):
    jobs, table = build(old, prior)
    out.mkdir()
    dump(out/"jobs.json", jobs)
    dump(out/"map.json", table)
    counts = {k: sum(bool(v and v["refs"][k]) for v in table) for k in ARMS}
    dump(out/"seal.json", dict(original=ORIGINAL, geo=GEO, code=digest(Path(__file__)),
         protocol=digest(PROTOCOL), coverage=counts, files={p: digest(out/p) for p in ("jobs.json", "map.json")}))
    print(counts, len(jobs), digest(out/"jobs.json"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("old", "prior", "out"):
        cli.add_argument(key, type=Path)
    run(**vars(cli.parse_args()))
