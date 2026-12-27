"""Replay raw training observations and seal decisions BEFORE scoring.

python -B scripts/mq83_predict.py MQ57 MQ58 MQ60 MQ16 MQ8 MQ37_RUN MQ61 D4 D8 M4 M8 T4 T8 NEW
The six final input folders are the two captures for each HICO stream.
"""
import argparse
from pathlib import Path

import numpy as np
from mq8_data import digest, dump, pair
from mq30_data import plan, components
from mq39_inputs import rows
from mq61_score import array
from mq77_inputs import SEALS, MAP, VIEWS, MODELS, load, capture
from mq77_policy import require, sign, order
import mq83_mapping
from mq83_mapping import policies, geometry, valid

PLAN = "6a79d375d9a21fa024d541c9f26fbfc489ccfea3d476ffc6aaf2b8a2723f3339"
PROTOCOL = Path(__file__).resolve().parents[1]/"reports/mq83_mapping/protocol.md"
POSE = ("f8131ed997aa1c14c4f605ac1acab7dad01a079cf288800a318904af4f796a1a",
        "fc70647f4720c296bebaa1fd4681cad207f1af52a13a80806f4a51da996a1dba")
PRIOR = "29f26b8ca7df7d1b15aaa065b8f53563e197e9c17f351e3113a2d6cdb02e80ff"
PANELS = {"source": (84, 26, 2), "transfer": (128, 65, 49), "mirror": (184, 41, 15)}


def save(out, panel, state, hand, conf, controls, blocks, groups, raw):
    pair_ix, single = state == 3, abs(state) == 1
    rest = ~(pair_ix | single)
    require(tuple(int(mask.sum()) for mask in (pair_ix, single, rest)) == PANELS[panel], "routing")
    ctrl = {name: np.array([c.get(name, 0) for c in controls])
            for name in ("shoulder", "elbow", "wrist")}
    if panel != "mirror":
        np.testing.assert_array_equal(ctrl["wrist"], hand)
    codes = np.unique(blocks, return_inverse=True)[1]
    info = dict(state=state, hand=hand, block=codes, group=groups, **ctrl)
    for k, (margins, direct) in raw.items():
        choices = policies(state, hand, margins, direct, conf, **ctrl)
        np.savez(out/f"{panel}_{k}.npz", **choices, action=sign(margins.mean(axis=1)))
    np.savez(out/f"{panel}.npz", **info)
    return dict(n=len(state), groups=len(set(groups)), blocks=len(set(codes)),
                pair=int(pair_ix.sum()), single=int(single.sum()), fallback=int(rest.sum()),
                calls=dict(hand=2*int((~single).sum()), direct=2*len(state),
                           quality=2*int(rest.sum() + (pair_ix & (sign(conf) == 0)).sum())))


def hico(photos, panel, pose, stream, raw):
    second = panel == "transfer"
    joints = load(pose/"pose/joints.json", POSE[second])
    links = load(stream/"map.json", MAP[second])
    jobs = load(stream/"jobs.json")
    state, hand, conf, controls, take, plain = [], [], [], [], [], []
    for i, (v, data, link) in enumerate(zip(photos, joints, links, strict=True)):
        size, points = v["size"], data["joints"]
        left, right = points[9:11]
        one, two = valid(left, size), valid(right, size)
        code = int(two) - int(one)
        if one and two:
            code = 3 if left[0] != right[0] else 2
        state.append(code)
        require(data["i"] == i, "pose position")
        conf.append(right[2] - left[2])
        if second:
            plain.append(link["direct"])
            d = jobs[plain[-1]]
            require(link["count"] == int(one)+int(two) and d["i"] == i
                    and not d["points"] and d["sha"] == v["sha"], "direct positions")
            ref = link["action"] if link["count"] == 2 else None
        else:
            plain.append(i)
            ref = link["refs"]["R"]
        require((ref is not None) == (code == 3), "pair positions")
        if code == 3:
            j, index = ref
            job = jobs[j]
            ordered = sorted((left[:2], right[:2]))
            require(job["points"] == ordered and job["i"] == i and job["sha"] == v["sha"]
                    and job["name"] == v["name"] and index == int(left[0] > right[0]), "binding")
            take.append(j)
            controls.append(geometry(points, size, ordered))
            hand.append(1 - 2*index)
        else:
            controls.append({})
            hand.append(0)
    state = np.array(state)
    outputs = {}
    for k, (src, act) in raw.items():
        margins = np.zeros((len(state), 2))
        margins[state == 3] = order(act[take])
        outputs[k] = margins, sign(order(src[plain, :2], True).mean(1))
    nouns = np.array([r["name"] for r in photos])
    return state, np.array(hand), np.array(conf), controls, nouns, nouns, outputs


def mirror(base, archive, prior, old):
    sealed = load(old/"input/seal.json", PRIOR)
    path = old/"input/target.npz"
    require(digest(path) == sealed["files"][path.name], "mirror input")
    data = array(path)
    public, idx, _, _ = plan(base)
    cohort = rows(base, archive, prior, "full")
    ids = np.array([i for i, *_ in cohort])
    np.testing.assert_array_equal(ids, data["ids"])
    np.testing.assert_array_equal(components(public, idx)[ids], data["cluster"])
    controls = []
    for (_, image, joints, _), h in zip(cohort, data["h"], strict=True):
        size = image["size"]
        ordered, left = pair(joints, *size)
        require(h == (0 if left is None else 1-2*left), "hand alignment")
        controls.append(geometry(joints, size, ordered) if h else {})
    raw = {k: (order(data[k]), sign(order(data[k+"_choice"], True).mean(1))) for k in MODELS}
    return (data["state"], data["h"], data["conf"], controls,
            [public[i]["question"] for i in ids], data["cluster"], raw)


def run(old, mid, new, base, archive, prior, mq61, captures, out):
    require(digest(PROTOCOL) == PLAN, "protocol")
    sources = [load(root/"score/seal.json", pin)
               for root, pin in zip((old, mid, new), SEALS, strict=True)]
    photos = [load(root/"blind/views.json", pin) for root, pin in zip((old, new), VIEWS)]
    require(len({r["sha"] for view in photos for r in view}) == 354 and
            {r["name"] for r in photos[0]}.isdisjoint(r["name"] for r in photos[1]), "overlap")
    loc = (old/"blind/seal.json", mid/"geometry/jobs.json", new/"pose/jobs.json")
    sizes = (112, len(load(loc[1])), len(load(loc[2])))
    raw, versions = {}, {}
    for j, k in enumerate(MODELS):
        streams = []
        for i, src in enumerate(sources):
            pin = src["captures" if i == 2 else "source"][k]
            z, _, v = capture(captures[2*i+j], pin, k, loc[i], sizes[i])
            require(versions.setdefault(k, v) == v, "model revision")
            streams.append(z)
        raw[k] = streams
    inputs = dict(source=hico(photos[0], "source", old, mid/"geometry",
                             {k: (z[0], z[1]) for k, z in raw.items()}),
                  transfer=hico(photos[1], "transfer", new, new/"pose",
                                {k: (z[2], z[2]) for k, z in raw.items()}),
                  mirror=mirror(base, archive, prior, mq61))
    out.mkdir()
    audit = {p: save(out, p, *v) for p, v in inputs.items()}
    dump(out/"seal.json", dict(panels=audit, versions=versions, plan=PLAN, reader=digest(Path(__file__)),
                               method=digest(Path(mq83_mapping.__file__)),
                               files={f.name: digest(f) for f in out.iterdir()}))
    print(audit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs=7, type=Path)
    parser.add_argument("captures", nargs=6, type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(*args.roots, args.captures, args.out)
