"""Compute MQ79 predictions and a label-free reversal audit.

python -B scripts/mq79_predict.py DATA CAPTURE NEW
All policies here output interventions, zero means keep the existing M baseline.
"""
import argparse
from pathlib import Path

import numpy as np
import mq79_axis
import mq79_capture
import mq79_prepare
from mq8_data import digest, dump, read
from mq61_score import array
from mq77_inputs import load, seal
from mq77_policy import require
from mq79_capture import PIN, REV, DEPTH, PROMPTS, FLOOR
from mq79_axis import decide, distance, visual, audit


def versions():
    return dict(protocol=digest(mq79_prepare.PROTOCOL), prepare=digest(Path(mq79_prepare.__file__)),
                capture=digest(Path(mq79_capture.__file__)), policy=digest(Path(mq79_axis.__file__)),
                predict=digest(Path(__file__)))


def run(data, cap, out):
    v = versions()
    meta, runmeta = [seal(p, digest(p/"seal.json")) for p in (data, cap)]
    cfg = load(cap/"config.json")
    require(meta["code"] == v["prepare"] and meta["protocol"] == v["protocol"]
            and cfg["code"] == runmeta["code"] == v["capture"]
            and cfg["images"] == PIN and cfg["revision"] == REV and cfg["depth"] == DEPTH
            and cfg["prompts"] == PROMPTS and runmeta["count"] == 91, "provenance")
    images = load(data/"images.json", PIN)
    pairs = load(data/"pair.json")
    base = array(data/"meta.npz")
    scores, pilot = [read(cap/(k+".jsonl")) for k in ("scores", "pilot")]
    require(len(scores) == len(pairs) == len(images) == 91 and len(pilot) == 4, "coverage")
    view, depth, vert, costs = [], [], [], []
    for j, (row, pair, im) in enumerate(zip(scores, pairs, images, strict=True)):
        w, h = im["size"]
        require(row["i"] == j and row["sha"] == im["sha"] and row["free"] >= FLOOR
                and np.shape(row["tokens"]) == (2, 4) and np.min(row["tokens"]) > 0,
                "order, pixels or budget")
        if j < 4:
            require(all(pilot[j][k] == row[k] for k in ("logits", "tokens", "sha")), "repeat")
        maps = np.load(cap/"maps"/f"{j}.npy", allow_pickle=False)
        require(maps.shape == (2, h, w), "maps")
        p, q = pair["centers"]
        view.append(visual(row["logits"]))
        depth.append(distance(maps, [p, q]))
        vert.append(q[1]-p[1])
        costs.append(np.sum(row["tokens"]))
    def col(name):
        return np.array([p[name] for p in pairs])
    ix = col("i")
    expect = base["depth"] & (base["part"] != "hand") & (base["h"] != 0)
    np.testing.assert_array_equal(ix, np.flatnonzero(expect))
    d = decide(np.array(view), np.array(depth), np.array(vert), col("head"), col("axis"),
               col("sign"), base["h"][ix])
    d.update(ix=ix, one=col("people") == 1, frequent=base["frequent"][ix], category=col("category"))
    counts = audit(d, base["group"][ix], d["category"])
    counts["cost"] = dict(photos=len(pairs), vlm_inputs=8*len(pairs), tokens=int(sum(costs)),
                          depth_inputs=2*len(pairs), peak_mib=runmeta["peak_mib"],
                          seconds_with_pilot_and_load=runmeta["seconds"],
                          measured_forward_seconds=sum(r["seconds"] for r in scores))
    out.mkdir()
    np.savez(out/"decisions.npz", **d)
    dump(out/"audit.json", counts)
    dump(out/"seal.json", dict(versions=v, data=digest(data/"seal.json"),
         capture=digest(cap/"seal.json"), files={f.name:digest(f) for f in out.iterdir()}))
    print("no-label gate", counts["gate"], counts["cost"])
    for tag in ("all", "person_only", "rare", "H", "T", "board", "step"):
        r = counts["rows"][tag]
        print(tag, {k: c["n"] for k, c in r["counts"].items()}, r["upper"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "cap", "out"):
        cli.add_argument(name, type=Path)
    run(**vars(cli.parse_args()))
