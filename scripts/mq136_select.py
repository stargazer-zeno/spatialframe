"""Build MQ136 geometry and the complete image-only depth request, without answers.

python -B scripts/mq136_select.py MQ16 MQ33 MQ79 CAPTURE MQ80 MQ134 MQ135 NEW
Publish only coverage.json. Keep the row order and all image locators private.
"""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from mq8_data import digest, dump, read
from mq30_data import plan
from mq31_chains import extract, select, endpoints
from mq33_inputs import image
from mq61_score import array
from mq72_agent import parse as relation
from mq77_inputs import seal, load
from mq77_policy import require, sign
from mq79_prepare import parse
from mq80_depth import PARENT
from mq105_prepare import SOURCES
from mq134_lock import selection
from mq135_select import PRIOR, choices, observe

PLAN = Path(__file__).resolve().parents[1]/"reports/mq136_direction/protocol.md"
BEFORE = "47335a17b7224ce4fe2aff5647d9eb8f5e05d9269eabfde6867f8000afd95c18"
DEPTH = "8c8dbd7eefac3a82380e5182c22c56dfbc7909c387fb0d08c7dff4d74827dd78"
same = np.testing.assert_array_equal


def historical(old, capture, controls):
    """The 91 indices are local to MQ79. Compare photos only via byte hashes."""
    require(seal(controls/"freeze", DEPTH)["parent"] == PARENT, "depth provenance")
    parent = load(old/"decisions/seal.json", PARENT)
    data = seal(old/"data", parent["data"])
    meta = seal(capture, parent["capture"])
    config = load(capture/"config.json")
    rows = load(old/"data/images.json", config["images"])
    require(config["images"] == data["files"]["images.json"] and
            len(rows) == meta["count"] == len({r["sha"] for r in rows}) == 91, "capture order")
    for j, row in enumerate(rows):
        a = np.load(capture/"maps"/f"{j}.npy", allow_pickle=False, mmap_mode="r")
        require(f"maps/{j}.npy" in meta["files"] and a.shape == (2, *row["size"][::-1])
                and a.dtype == np.float32, "depth file")
    return {r["sha"] for r in rows}


def project(pts, size, part):
    """Return the MQ80 low vote in body order, and retain screen centers separately."""
    body = extract(pts, size, "coco133")
    begin, end = endpoints(body, part)
    pair = select(body, size, part, "middle")
    if pair is None:
        return 0, 0, [], "spacing" if all(begin + end) else "missing"
    centers = sorted(pair[0])
    mapping = 1 if pair[0][0] == centers[0] else -1
    low = int(sign(centers[1][1]-centers[0][1]))*mapping
    return mapping, low, centers, "pair" if low else "tie"


def scopes(z):
    depth = z["direction"]
    known = depth & (z["pol"] != 0)
    chosen = depth & (z["box"] > 0)
    pair = z["mapping"] != 0
    height = z["height"] != 0
    main = known & (z["low"] != 0)
    extra = known & ~pair & height
    return dict(direction=depth, known=known, person=chosen, located=known & chosen,
                bilateral=pair, height=height, unresolved=height & ~known,
                main=main, extra=extra, extended=main | extra, rest=depth & ~(main | extra))


def inventory(d, z, mask):
    def hist(x):
        return dict(Counter(x[mask]))
    return dict(n=int(mask.sum()), groups=len(set(d["group"][mask])), parts=hist(d["part"]),
                category=hist(z["category"]), route=hist(d["route"]), status=hist(z["status"]),
                positive=int((z["pol"][mask] > 0).sum()), negative=int((z["pol"][mask] < 0).sum()),
                one=int((z["people"][mask] == 1).sum()), frequent=int(z["frequent"][mask].sum()),
                existing_depth=int(z["exists"][mask].sum()))


def request(row, size):
    key = dict(name=row["name"], sha=row["sha"], size=size)
    image(key).close()
    return key


def main(source, lower, old, capture, controls, previous, last, out):
    d = selection(previous, PRIOR)
    seal(last/"selected", BEFORE)
    prior = array(last/"selected/observations.npz")
    same(d["ids"], prior["ids"])
    public, _, _, parts = plan(source)
    existing = historical(old, capture, controls)
    seal(lower/"data", SOURCES["lower"])
    raw = {r["sha"]: r for r in read(lower/"data/raw.jsonl")}
    require(len(raw) == 369 and len(set(d["sha"])) == len(d["ids"]) == 609, "roster")
    questions = [public[i]["question"] for i in d["ids"]]
    codes = np.array([relation(q) for q in questions])
    norm = [" ".join(q.lower().split()) for q in questions]
    counts = Counter(q for q, k in zip(norm, codes) if k == "depth")
    require(sum(counts.values()) == 154 and sorted(counts.values())[-2:] == [12, 15], "frequency rule")
    direction = d["eligible"] & (codes == "depth")
    same(direction, d["eligible"] & (d["code"] == "depth"))
    z = dict(ids=d["ids"], direction=direction, exists=np.isin(d["sha"], sorted(existing)),
             frequent=np.array([counts[q] >= 12 for q in norm]),
             category=np.full(609, "", "U12"), status=np.full(609, "", "U12"),
             **{k: np.zeros(609, int) for k in ("axis", "pol", "box", "people", "mapping", "low", "height")})
    coords = {}
    for i in np.flatnonzero(direction):
        idx, part, q = d["ids"][i], d["part"][i], questions[i]
        item = public[idx]
        require(item["sha"] == d["sha"][i] and parts[idx] == part, "row alignment")
        row = raw[item["sha"]]
        size = row["boxes"][0][2:]
        z["axis"][i], z["pol"][i], z["category"][i] = parse(q)
        box, _, people = choices(q, row, size)
        z["box"][i], z["people"][i] = box or -1, people
        require((box or -1) == d["index"][i] and people == prior["people"][i], "selection")
        z["status"][i] = "no_box"
        if box:
            pts = row["joints"][box]
            h, low, centers, status = project(pts, size, part)
            z["mapping"][i], z["low"][i], z["status"][i] = h, low, status
            z["height"][i] = -observe(q, pts, size)[2]
            if h:
                coords[i] = centers
    same(z["height"][direction], -prior["QF"][direction])
    same(z["mapping"][direction], d["alt"][direction])
    panels = scopes(z)
    stats = {k: inventory(d, z, m) for k, m in panels.items()}
    require(stats["direction"]["n"] == 61 and stats["direction"]["existing_depth"] == 0
            and stats["height"]["n"] == 27, "panel or archive changed")
    images, lookup = [], []
    for i in np.flatnonzero(panels["main"]):
        row = public[d["ids"][i]]
        images.append(request(row, raw[row["sha"]]["boxes"][0][2:]))
        lookup.append(dict(i=int(i), centers=coords[i], mapping=int(z["mapping"][i]), pol=int(z["pol"][i])))
    pixels = sum(2*r["size"][0]*r["size"][1] for r in images)
    stats["depth_request"] = dict(images=len(images), views=2*len(images), pixels=pixels,
                                  fp32_bytes=pixels*4, historical_images=len(existing))
    out.mkdir()
    np.savez(out/"observations.npz", **z)
    for k, obj in (("coverage", stats), ("images", images), ("points", lookup)):
        dump(out/(k+".json"), obj)
    dump(out/"seal.json", dict(code=digest(Path(__file__)), plan=digest(PLAN), previous=PRIOR,
         last=BEFORE, depth=DEPTH, raw=SOURCES["lower"], files={k: digest(out/k) for k in
         ("observations.npz", "images.json", "points.json", "coverage.json")}))
    for k in ("direction", "main", "extra", "depth_request"):
        print(k, stats[k])
    print(digest(out/"seal.json"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("paths", nargs=8, type=Path)
    main(*cli.parse_args().paths)
