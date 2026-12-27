"""Lock MQ90 routes and privileged predictions separately from scoring.

python -B scripts/mq90_inputs.py HAKE HALPE HICO MQ57 MQ60 MQ83 MQ84 MQ87 NEW
Consumes pinned training annotations, JPEGs and existing predictions only.
"""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from mq8_data import digest, dump, POSE_SHA
from mq23_join import interactions, match, training
from mq38_source import read, PINS
from mq44_actors import object_groups
from mq58_pose import reliable
from mq77_inputs import load, seal, VIEWS, MODELS
from mq77_policy import require
from mq83_predict import POSE
from mq83_score import BLIND
from mq90_rules import decide

PLAN = "33d320031f47c9e221f590d09ff9857bdccc03ca0a94049ec54b20227d88fc36"
PROTOCOL = Path(__file__).resolve().parents[1]/"reports/mq90_grounding/protocol.md"
META = "633a49ff444c883c35cfbb38852616fca7150b20b6752d75156753078816de07"
PANEL = "c65af29dd2ec99d525c17c7a1f70b24914090fb245de73db7ec6243d4f236cc4"
CROSS = "af87988df5056351812e80966808e56d64df95ff752a5f1850ef30b9925456f5"
TIMING = "dca91e43e2a889d8b2aed704c97439d8bde128bedfc410e092034585893ad8d2"
CPOSE = "e753b8171bdd484c1a3a487a51da5b85a64ef5fcddc98e7e13f320d3de94c873"
SIZES = {"source": (112, 28), "transfer": (242, 25), "crossed": (68, 17)}


def route(wrists, size):
    l, r = wrists
    require(np.isfinite(wrists).all(), "pose values")
    a, b = reliable(l, size), reliable(r, size)
    if a and b:
        h = int(l[0] < r[0]) - int(l[0] > r[0])
        return 3 if h else 2, h
    return int(b)-int(a), 0


def frozen(panel, a, b, c, state, h, names):
    cross = panel == "crossed"
    if not cross:
        with np.load(a/"blind"/f"{panel}.npz") as m:
            for k, x in zip(("state", "hand", "group"), (state, h, names)):
                np.testing.assert_array_equal(m[k], x)
    result = {}
    for key in MODELS:
        if cross:
            with np.load(c/"blind"/f"{key}.npz") as m:
                np.testing.assert_array_equal(state, m["state"])
                np.testing.assert_array_equal(h, m["wrist"])
                d = {k: m[k] for k in "DLNE"}
                action = m["action_L"]
        else:
            with np.load(a/"blind"/f"{panel}_{key}.npz") as m:
                d = dict(L=m["hand"], D=m["direct"])
                action = m["action"]
            if panel == "transfer":
                with np.load(b/"blind"/f"transfer_{key}.npz") as m:
                    np.testing.assert_array_equal(m["rows"], np.flatnonzero(state == 3))
                    np.testing.assert_array_equal(m["old"], d["L"])
                    np.testing.assert_array_equal(m["direct"], d["D"])
                    d.update(N=m["N"], E=m["E"])
        proposal = np.where(abs(state) == 1, state, d["D"])
        np.testing.assert_array_equal(d["L"], np.where(state == 3, action*h, proposal))
        for k, x in d.items():
            require(x.shape == state.shape and np.isin(x, (-1, 1)).all(), "frozen answer")
            if k != "D":
                np.testing.assert_array_equal(x[state != 3], proposal[state != 3])
        result[key] = [dict(zip(d, map(int, vals))) for vals in zip(*d.values(), strict=True)]
    return result


def target(v, labels, people, hoi):
    # The old cohort construction uses action annotations. Do not pass its
    # side, Halpe landmarks, or person ID to the decision functions.
    hits = [t for t in interactions(labels, hoi, people, Counter())
            if t["name"] == v["name"] and list(t["human"]) == v["person"]
            and list(t["pose"]["size"]) == v["size"]]
    if len(hits) != 1:
        return None, None, "unlinked"
    obj, actor = hits[0]["obj"], hits[0]["pose"]["person"]
    humans = {tuple(k["human_bbox"]) for k in labels if tuple(k["object_bbox"]) == obj
              and hoi[k["hoi_id"]][0] == v["name"] and [k["width"], k["height"]] == v["size"]}
    others = [match(b, tuple(v["size"]), people) for b in humans if list(b) != v["person"]]
    reuse = "unique"
    if others:
        reuse = "uncertain" if any(isinstance(x, str) for x in others) else "same"
        if any(x["person"] != actor for x in others if not isinstance(x, str)):
            reuse = "shared"
    return obj, actor, reuse


def view(raw, joint, index, images, files):
    v = {k: raw[k] for k in ("person", "sha", "name", "size")}
    file = training(Path(raw["image"]).name)
    src, p = files[file], images/file
    require(src["lfs"]["sha256"] == v["sha"] == joint["sha"] == digest(p)
            and src["size"] == src["lfs"]["size"] == p.stat().st_size
            and joint["i"] == index and joint["evidence_verified"] is False, "image/pose")
    with Image.open(p) as im:
        require(list(im.size) == v["size"] and im.format == "JPEG", "raster")
    return v, file


def run(hake, halpe, images, first, second, a, b, c, out):
    require(digest(PROTOCOL) == PLAN, "plan")
    for archive, pin in zip((a, b, c), (BLIND, TIMING, CROSS)):
        seal(archive/"blind", pin)
    seal(c/"panel", PANEL)
    require(seal(c/"pose", CPOSE)["weight"] == POSE_SHA, "weight")
    meta = load(first/"hico_meta.json", META)
    files = {training(Path(r["rfilename"]).name): r for r in meta["siblings"]
             if r["rfilename"].endswith(".jpg")}
    require(len(files) == sum(k["rfilename"].endswith(".jpg") for k in meta["siblings"]), "LFS")
    people, hoi, examples = read(hake, halpe)
    rows, groups, evidence = [], {}, []
    for j, (panel, src) in enumerate(zip(SIZES, (first, second, c))):
        if j < 2:
            views = load(src/"blind/views.json", VIEWS[j])
            joints = load(src/"pose/joints.json", POSE[j])
        else:
            views = load(src/"panel/views.json")
            joints = load(src/"pose/joints.json")
        names = [v["name"] for v in views]
        groups[panel] = set(names)
        require((len(views), len(set(names))) == SIZES[panel], "panel")
        wrists = [m["joints"][9:11] for m in joints]
        codes = [route(w, v["size"]) for w, v in zip(wrists, views, strict=True)]
        saved = frozen(panel, a, b, c, *map(np.array, zip(*codes)), names)
        for i, (raw, joint) in enumerate(zip(views, joints, strict=True)):
            v, file = view(raw, joint, i, images, files)
            labels = examples[file]["labels"]
            obj, actor, reuse = target(v, labels, people[file], hoi)
            pool = object_groups(hoi, {file: examples[file]}, 0)[file, tuple(v["size"]), v["name"]]
            points = [w[:2] for w in wrists[i]]
            state, h = codes[i]
            intervention = decide(v["person"], points, pool, obj, state == 3)
            rows.append(dict(panel=panel, i=i, sha=v["sha"], name=v["name"], state=state, h=h,
                             reuse=reuse, **intervention, **{k: saved[k][i] for k in MODELS}))
            evidence.append(dict(**v, file=file, actor=actor, obj=obj, pool=sorted(pool), wrists=wrists[i]))
    require(len(set(r["sha"] for r in rows)) == len(set(v["file"] for v in evidence)) == 422
            and groups["source"].isdisjoint(groups["transfer"])
            and groups["crossed"] <= groups["source"] | groups["transfer"], "exposure")
    out.mkdir()
    dump(out/"decisions.json", rows)
    dump(out/"evidence.json", evidence)
    dump(out/"seal.json", dict(protocol=PLAN, archives=[BLIND, TIMING, CROSS, PANEL, CPOSE, *POSE,
                                                      *VIEWS, META], revision=meta["sha"], inputs=PINS,
                              files={p.name: digest(p) for p in sorted(out.glob("*.json"))}))
    print(len(rows), "locked", digest(out/"seal.json"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for field in "hake halpe images mq57 mq60 mq83 mq84 mq87 out".split():
        ap.add_argument(field, type=Path)
    run(*vars(ap.parse_args()).values())
