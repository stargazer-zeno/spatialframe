"""Freeze the MQ176 training panel and check both historic Qwen baselines.

python -B scripts/mq176_roster.py RUNS NEW_DIR
Local outputs separate image requests and prompt fingerprints from old votes.
"""
import argparse
from collections import Counter
from pathlib import Path
import numpy as np
from mq8_data import digest, dump
from mq34_views import specifications
from mq77_inputs import load, seal
from mq77_policy import require, sign
from mq150_data import run, same, MIRROR, sealed, array
from mq166_lock import bind
import mq176_views as views

IMAGES = "2a90eb33cf5e66751db06e147f626236b4ff20661772c6d8b17fce881e490b64"
PROTOCOL = Path(__file__).resolve().parents[1]/"reports/mq176_verify/protocol.md"
PIN = "aada5fb55e1141ebced80a03130ce7f750f917080512a6809bb86a0e07ef6a19"


def versions():
    require(digest(PROTOCOL) == PIN, "protocol drift")
    return [PIN, IMAGES, MIRROR, digest(Path(views.__file__)), digest(Path(__file__))]


def stage(root, out):
    version = versions()
    archive = run(root, "138_integrated")
    d, routes, hist = sealed(archive, MIRROR)
    fields = array(archive/"blind/costs.npz")["Full"]
    bank = dict(bind(root))
    require(tuple(bank) == ("q4", "q8"), "model order")
    side = bank["q4"]["h"]
    ix = np.flatnonzero(bank["q4"]["branch"])
    same(ix, np.flatnonzero([r["kind"] == "original" for r in routes["Full"]]))
    same(fields[ix, 0], np.full(223, 2))
    for j, z in enumerate(bank.values()):
        for k in ("ids", "sha", "group", "part"):
            same(d[k], z[k])
        same(ix, np.flatnonzero(z["branch"]))
        same(z["base"], hist["Full"][:, j])
        same(z["h"], side)
        same(sign(z["mark"][ix].mean(1)), hist["Full"][ix, j])
    rows = run(root, "91_internvl")/"inputs"
    seal(rows, IMAGES)
    items = load(rows/"rows.json")
    mapped = {r["i"]: r for r in items}
    require(len(mapped) == len(items) == 609 and set(mapped) == set(d["ids"]), "image keys")
    req, stamps = [], []
    for i in ix:
        r = mapped[d["ids"][i]]
        route = routes["Full"][i]
        same([r["h"], route["order"]], [side[i]]*2)
        same(r["xy"], route["xy"])
        require(r["photo"]["sha"] == d["sha"][i] and r["part"] == d["part"][i]
                and Path(r["photo"]["name"]).name == r["photo"]["name"], "request")
        record = {k:r[k] for k in ("photo", "xy", "part", "question")}
        rgb, text, stamp = views.inputs(record)
        specs, _ = specifications(r, r["part"], dict(original=r["xy"]))
        for swap, spec in enumerate(specs[2:]):
            require(spec[1:] == (text["L"], r["xy"], swap), "original markup")
        require(len(specs) == 4, "original pair")
        req.append(record)
        stamps.append(stamp)
    parts = dict(Counter(d["part"][ix]))
    require(parts == dict(hand=172, foot=35, leg=16) and
            len({s for st in stamps for s in st["rgb"]}) == 446, "render coverage")
    mark = np.stack([v["mark"][ix] for v in bank.values()], 1)
    out.mkdir()
    dump(out/"requests.json", req)
    dump(out/"stamps.json", stamps)
    dump(out/"pilot.json", {k: (mark[:8, j]*side[ix[:8], None]).tolist()
                            for j, k in enumerate(bank)})
    np.savez_compressed(out/"history.npz", ids=d["ids"], group=d["group"], sha=d["sha"],
                        part=d["part"], ix=ix, h=side[ix], mark=mark, fees=fields,
                        full=hist["Full"][:, :2], direct=hist["D"][:, :2])
    dump(out/"scope.json", dict(n=len(d["ids"]), groups=len(set(d["group"])), changed=len(ix),
                                 selected_groups=len(set(d["group"][ix])), parts=parts))
    dump(out/"seal.json", dict(versions=version, files={p.name: digest(p) for p in sorted(out.iterdir())}))
    print(parts, "selected groups", len(set(d["group"][ix])))
    print("panel", digest(out/"seal.json"))


def panel(path, pin):
    meta = seal(path, pin)
    require(meta["versions"] == versions(), "panel version")
    return array(path/"history.npz")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    stage(**vars(p.parse_args()))
