"""Seal HICO sides from the pre-score MQ83/MQ84/MQ87 archives after box lock.

python -B scripts/mq128_replay.py SELECTED PIN MQ83 MQ84 MQ87 NEW
No MQ90 reference bundle, actor boxes, supplied object boxes or labels enter here.
"""
import argparse
from pathlib import Path
import numpy as np
from mq8_data import digest, dump
from mq77_inputs import load, seal, MODELS
from mq77_policy import require
from mq90_inputs import SIZES, BLIND, TIMING, CROSS, frozen
import mq128_select as routes


def sides(r, fallback):
    require(r["slot"] in (-1, 0, 1) and r["top"] in (-1, 0, 1)
            and fallback in (-1, 1), "invalid side")
    p = r["slot"] or fallback
    return dict(Top=r["top"] or fallback, P=p, F=p, W5=p)


def main(folder, pin, source, timing, crossed, out):
    meta = seal(folder, pin)
    require(meta["code"] == digest(Path(routes.__file__)) and meta["protocol"] == digest(routes.PLAN),
            "selection")
    for archive, stamp in zip((source, timing, crossed), (BLIND, TIMING, CROSS), strict=True):
        seal(archive/"blind", stamp)
    rows = load(folder/"routes.json")
    pos = 0
    outputs, report = [], {}
    for tag, (n, _) in SIZES.items():
        group = rows[pos:pos+n]
        pos += n
        state, h, names = [np.array([r[k] for r in group]) for k in ("state", "h", "name")]
        saved = frozen(tag, source, timing, crossed, state, h, names)
        panel = []
        for i, r in enumerate(group):
            fallback = {m: saved[m][i]["L"] for m in MODELS}
            answers = {m: sides(r, fallback[m]) for m in MODELS}
            panel.append(dict(panel=tag, i=i, sha=r["sha"], answers=answers, fallback=fallback))
        outputs.extend(panel)
        report[tag] = dict(detector=n, pose=n, wrist=int(sum(bool(r["slot"]) for r in group)),
                           L=sum(not r["slot"] for r in group), new_forward=0,
                           fallback_disagreement=sum(v["answers"]["q4"]["P"] != v["answers"]["q8"]["P"]
                                                     for v in panel))
    require(pos == len(outputs) == len(rows) == 422, "coverage")
    out.mkdir()
    dump(out/"outputs.json", outputs)
    dump(out/"budget.json", report)
    dump(out/"seal.json", dict(selected=pin, code=digest(Path(__file__)), sources=[BLIND, TIMING, CROSS],
         files={k: digest(out/k) for k in ("outputs.json", "budget.json")}))
    print(report, digest(out/"seal.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("folder", "pin", "source", "timing", "crossed", "out"):
        p.add_argument(name, type=str if name == "pin" else Path)
    main(**vars(p.parse_args()))
