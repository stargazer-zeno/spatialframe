"""Recheck the 354 source photos and 609 historical training inputs for MQ74.

python -B scripts/mq74_photos.py BASE MQ57 MQ60 MQ69 NEW
Only fingerprints, near-duplicate candidates and aggregate counts are saved.
"""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import combinations
from pathlib import Path
import numpy as np
from PIL import Image

from mq8_data import IMAGES, digest, dump
from mq16_fit import require, load
from mq30_data import plan, components
from mq57_panel import mirror
from mq61_score import array
from mq64_data import archive
from mq69_data import PHOTOS

DATA = "af319db0bb3b7c16bf870a5e9a97bde1429a97ac0eb8c60bc7b2113877090b67"


def dhash(image):
    p = np.array(image.convert("L").resize((9, 8), Image.Resampling.LANCZOS))
    return int.from_bytes(np.packbits(p[:, 1:] > p[:, :-1]).tobytes(), "big")


def fingerprint(path, sha, block, group, name):
    require(digest(path) == sha, "image bytes")
    with Image.open(path) as im:
        rgb = im.convert("RGB")
        return dict(sha=sha, group=group, block=block, label=name, size=list(rgb.size),
                    raw=sha256(rgb.tobytes()).hexdigest(), bits=dhash(rgb))


def clusters(rows):
    groups = {}
    for i, r in enumerate(rows):
        groups.setdefault((r["block"], r["group"]), []).append(i)
    ids = np.arange(len(rows))
    for members in groups.values():
        ids[members] = members[0]
    hits = []
    span = Counter()
    for i, j in combinations(range(len(rows)), 2):
        a, b = rows[i], rows[j]
        key = a["block"]+"_"+b["block"]
        d = (a["bits"] ^ b["bits"]).bit_count()
        if d <= 5:
            hits.append([i, j, d])
            span[key] += 1
            ids[ids == ids[j]] = ids[i]
    return dict(blocks=Counter(r["block"] for r in rows), groups=len(groups),
                combined=len(set(ids)), near_by_block=span, edges=len(hits),
                cross=sum(rows[i]["block"] != rows[j]["block"] for i, j, _ in hits),
                file_duplicates=len(rows)-len({r["sha"] for r in rows}),
                rgb_duplicates=len(rows)-len({(*r["size"], r["raw"]) for r in rows})), hits


def run(base, first, second, source, root):
    archive(source/"data", DATA)
    m = array(source/"data/meta.npz")
    rows, lookup, _, _ = plan(base)
    ids = m["ids"]
    np.testing.assert_array_equal(components(rows, lookup)[ids], m["group"])
    owners = {r["sha256"]: r["upstream_source"] for r in mirror()}
    private = []
    names = []
    for block, p, pin in zip(("first", "second"), (first, second), PHOTOS, strict=True):
        views = p/"blind/views.json"
        require(digest(views) == pin, "historical views")
        records = load(views)
        names.append({r["name"] for r in records})
        for r in records:
            private.append(fingerprint(Path(r["image"]), r["sha"], block, r["sha"], r["name"]))
    require(not names[0] & names[1] and len(private) == 354, "panel split")
    unknown = 0
    for j, g in zip(ids, m["group"], strict=True):
        r = rows[j]
        unknown += int(owners[r["sha"]] == "unknown")
        private.append(fingerprint(IMAGES/"images"/r["name"], r["sha"], "mirror", int(g), None))
    z, hits = clusters(private)
    z.update(unknown=unknown, item_types=list(map(len, names)))
    require(len(private) == 963 and z["groups"] == 838, "cohort")
    dump(root/"fingerprints.json", dict(rows=private, hits=hits))
    dump(root/"photos.json", z)
    print(z)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("base", "first", "second", "source", "root"):
        cli.add_argument(k, type=Path)
    run(**vars(cli.parse_args()))
