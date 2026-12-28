"""MQ123 single-side evidence masks from full-frame joints. No model margins.

python -B scripts/mq123_inputs.py MQ16 MQ8 MQ33 MQ122 NEW
Two sealed route folders feed separate invocations of the MQ122 archive adapter.
Only coverage.json is public.
"""
import argparse
from collections import Counter
from pathlib import Path
import numpy as np

from mq8_data import checked, digest, dump, read
from mq23_transfer import verify, PREDICTIONS
from mq30_data import components, plan
from mq77_inputs import load, seal
from mq77_policy import require
from mq105_prepare import SOURCES
from mq122_inputs import coverage
import mq122_policy as policy

PLAN = Path(__file__).resolve().parents[1]/"reports/mq123_partial/protocol.md"
SELECTED = "3543e096ff81489fe9f12afcb83cc6daca10f2d3c7530df862c6268208f1e471"
PARTS = ("hand", "foot", "leg")
ARMS = ("P", "D85")


def side_state(ok, part, j):
    """Return complete, no observations, or the surviving landmark family."""
    if part == "hand":
        n = sum(ok[91+21*j:112+21*j])
        return "complete" if ok[9+j] or n >= 5 else ("hand_points" if n else "none")
    if part == "foot":
        a, b = ok[19+3*j], any(ok[17+3*j:19+3*j])
        names = ("heel", "toe")
    else:
        require(part == "leg", "part")
        a, b = ok[13+j], ok[15+j]
        names = ("knee", "ankle")
    return "complete" if a and b else names[0] if a else names[1] if b else "none"


def evidence(pts, size, part):
    w, h = size
    x = np.asarray(pts, float)
    require(w > 0 and h > 0 and x.shape == (133, 3) and np.isfinite(x).all(), "pose")
    ok = (x[:, 2] >= .5) & (x[:, :2] >= 0).all(1) & (x[:, :2] < [w, h]).all(1)
    states = [side_state(ok, part, j) for j in (0, 1)]
    vote = int(states[1] == "complete")-int(states[0] == "complete")
    require(vote == policy.only_side(pts, size, part), "original pose convention")
    return vote, states[int(vote == -1)] if vote else "excluded"


def alter(r, state, arm):
    require(arm in ARMS and (r["kind"] == "single") == (state != "excluded"), "scope")
    if state == "excluded" or (arm == "P" and state == "none"):
        return dict(r)
    require(r["h"] == 0 and r["vote"] in (-1, 1) and r["order"] == 1 and not r["xy"], "single")
    return dict(r, kind="direct", vote=0)


def build(source, hand, lower, previous, out):
    public, idx, _, parts = plan(source)
    seal(previous/"selected", SELECTED)
    rows = load(previous/"selected/rows.json")
    verify(hand, {k: PREDICTIONS[k] for k in ("pose.seal.json", "inputs.seal.json")})
    index = {r["id"]: r["sha"] for r in checked(hand, "public.jsonl", "inputs.seal.json")}
    teacher = {r["id"]: r for r in checked(hand, "teacher.jsonl", "pose.seal.json")}
    seal(lower/"data", SOURCES["lower"])
    legs = {r["sha"]: r for r in read(lower/"data/raw.jsonl")}
    require(len(rows) == len({r["sha"] for r in rows}) == 609 and len(legs) == 369, "panel")
    ids = np.array([r["i"] for r in rows])
    groups = components(public, idx)[ids]
    states = []
    for r in rows:
        i, part, sha = r["i"], r["part"], r["sha"]
        require(parts[i] == part and sha == public[i]["sha"], "image")
        if part == "hand":
            key = idx[i]["id"]
            require(index[key] == sha, "teacher")
            pts, size = teacher[key]["joints"], teacher[key]["size"]
        else:
            raw = legs[sha]
            require(raw["boxes"][0][:2] == [0, 0], "frame")
            pts, size = raw["joints"][0], raw["boxes"][0][2:]
        vote, state = evidence(pts, size, part)
        require(vote == (r["vote"] if r["kind"] == "single" else 0), "side mapping")
        states.append(state)
    states = np.asarray(states)
    single = states != "excluded"
    partial = single & (states != "none")
    require(Counter(parts[ids][single]) == dict(hand=41, foot=24, leg=20), "original singles")
    report = {}
    for k in ("all", *PARTS):
        use = single if k == "all" else single & (parts[ids] == k)
        report[k] = dict(n=int(use.sum()), groups=len(set(groups[use])),
                         partial=int((partial & use).sum()), complete_loss=int((use & ~partial).sum()),
                         states=dict(Counter(states[use])))
    out.mkdir()
    dump(out/"coverage.json", report)
    np.savez(out/"masks.npz", ids=ids, part=parts[ids], group=groups, state=states)
    files = ["coverage.json", "masks.npz"]
    for arm in ARMS:
        folder = out/arm
        folder.mkdir()
        arm_rows = [alter(r, s, arm) for r, s in zip(rows, states, strict=True)]
        dump(folder/"rows.json", arm_rows)
        dump(folder/"coverage.json", dict(all=coverage(arm_rows)))
        dump(folder/"seal.json", dict(arm=arm, policy=digest(Path(policy.__file__)),
             files={k: digest(folder/k) for k in ("rows.json", "coverage.json")}))
        files.append(arm+"/seal.json")
    dump(out/"seal.json", dict(previous=SELECTED, plan=digest(PLAN), code=digest(Path(__file__)),
         files={k: digest(out/k) for k in files}))
    print(report, digest(out/"seal.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("paths", nargs=5, type=Path)
    build(*p.parse_args().paths)
