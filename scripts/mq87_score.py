"""Score MQ87 only after blind predictions have been sealed.

python -B scripts/mq87_score.py PANEL POSE BLIND NEW_JSON BLIND_SHA PANEL_SHA
"""
import argparse
from pathlib import Path

import numpy as np
from mq8_data import digest, dump
from mq58_score import match
from mq61_score import array
from mq77_inputs import MODELS, seal, load
from mq77_policy import require
from mq86_score import contrasts, SEED
from mq87_select import PLAN, PROTOCOL, cell
from mq87_decode import POLICIES
import mq87_decode

CONTROLS = ("D", "B", "F", "E", "L", "J")
PAIRS = {"action": ((0, 2), (1, 3)), "order": ((0, 1), (2, 3)), "both": ((0, 3), (1, 2))}


def blocks(group, cells):
    names = np.unique(group)
    idx = np.lexsort((cells, group))
    require(len(idx) == 4*len(names), "incomplete")
    np.testing.assert_array_equal(group[idx], np.repeat(names, 4))
    np.testing.assert_array_equal(cells[idx], np.tile(np.arange(4), len(names)))
    return idx.reshape(-1, 4)


def statistics(hit, idx):
    table = hit[idx]
    return dict(correct=int(sum(hit)), by_cell=table.sum(0).tolist(),
                worst=int(min(table.sum(0))), all_four=int(sum(table.all(1))),
                group_hist=np.bincount(table.sum(1), minlength=5).tolist(),
                paired={k: int(sum(int(np.sum(table[:, i] & table[:, j])) for i, j in z))
                        for k, z in PAIRS.items()})


def routes(state, use):
    return dict(n=int(sum(use)), pairs=int(sum(use & (state == 3))),
                single=int(sum(use & (abs(state) == 1))),
                direct=int(sum(use & np.isin(state, (0, 2)))))


def paths(d, y, ref, located, mask):
    """ref comes from matching automatic candidates to Halpe anatomical wrists."""
    def tally(use):
        h = ref[use]
        target = y[use]*h
        z = {}
        for k in "NREL":
            a = d["action_"+k][use]
            require(np.array_equal(d[k][use], a*d["wrist"][use]), "path")
            right = a == target
            same = h == d["wrist"][use]
            cancels = (a == -target) & ~same
            require(np.array_equal(d[k][use] == y[use], (right & same) | cancels), "cancellation")
            z[k] = dict(action=int(sum(right)), both=int(sum(right & same)),
                        cancel=int(sum(cancels)), correct=int(sum(d[k][use] == y[use])),
                        tie=int(sum(a == 0)))
        return dict(n=len(h), wrist=int(sum(d["wrist"][use] == h)),
                    elbow=int(sum(d["elbow"][use] == h)), agents=z)
    require(not np.any(located & (ref == 0)), "unmatched")
    return dict(matched=tally(mask & (ref != 0)), located=tally(mask & located))


def score(d, y, group, cells, ref, located):
    require(y.shape == group.shape == cells.shape == ref.shape == located.shape and
            np.isin(y, [-1, 1]).all(), "labels")
    idx = blocks(group, cells)
    np.testing.assert_array_equal(y, np.where(np.isin(cells, (1, 2)), 1, -1))
    state = d["state"]
    pair = state == 3
    require(not np.any(~pair & (ref != 0)), "outside pairs")
    hit = {}
    for k in POLICIES:
        require(d[k].shape == y.shape and np.isin(d[k], [-1, 0, 1]).all(), "prediction")
        if k != "D":
            fallback = np.where(abs(state) == 1, state, d["D"])
            np.testing.assert_array_equal(d[k][~pair], fallback[~pair])
        hit[k] = d[k] == y
    comparisons = {"N-"+k: (hit["N"], hit[k]) for k in (*CONTROLS, "R")}
    comparisons["R-E"] = hit["R"], hit["E"]
    effects = contrasts(comparisons, group)
    details = {}
    for k, mask in dict(full=np.ones_like(y, bool), pair=pair, single=abs(state) == 1,
                        direct=np.isin(state, (0, 2)), rare=cells % 2 == 0,
                        usual=cells % 2 == 1,
                        **{str(j): cells == j for j in range(4)}).items():
        details[k] = dict(**routes(state, mask), hits={a: int(sum(z[mask])) for a, z in hit.items()},
                          transitions={a: [int(sum(mask & x & ~z)), int(sum(mask & ~x & z))]
                                       for a, (x, z) in comparisons.items()})
    stats = {k: statistics(v, idx) for k, v in hit.items()}
    return dict(agents=stats, strata=details, effects=effects,
                ties={k: int(sum(d[k] == 0)) for k in POLICIES},
                paths=paths(d, y, ref, located, pair))


def gates(v):
    es, agents = v["effects"], v["agents"]
    n, e = agents["N"], agents["E"]
    return dict(gains=all(es["N-"+k]["net"] > 0 for k in CONTROLS),
                leave_one=all(es["N-"+k]["omit_min"] >= 0 for k in CONTROLS),
                interval=es["N-E"]["ci"][0] > 0,
                fixed_order=n["paired"]["action"] > e["paired"]["action"],
                fixed_action=n["paired"]["order"] > e["paired"]["order"],
                complete=n["all_four"] >= e["all_four"], rename=es["R-E"]["net"] > 0)


def run(panel, pose, blind, out, pin, source):
    info = seal(blind, pin)
    require(digest(Path(mq87_decode.__file__)) == info["decoder"] and
            info["plan"] == PLAN == digest(PROTOCOL), "sealed")
    pose_meta = seal(pose, info["pose"])
    require(pose_meta["source"] == source, "panel")
    meta = seal(panel, source)
    truth, views = (load(panel/k) for k in ("answers.json", "views.json"))
    require(len(truth) == 68 and all(not t["evidence_verified"] for t in truth), "provenance")
    joints, roles, jobs = (load(pose/k) for k in ("joints.json", "map.json", "jobs.json"))
    ref = np.zeros(len(truth), int)
    located = np.zeros(len(truth), bool)
    for i, (t, row, v, j) in enumerate(zip(truth, views, roles, joints, strict=True)):
        require(t["sha"] == row["sha"] == j["sha"] == jobs[v["direct"]]["sha"] and
                t["noun"] == row["name"] and t["h"] == int(t["wrists"][0][0] > t["wrists"][1][0]),
                "photo identity")
        if v["count"] == 2 and v["action"]:
            swap, located[i] = match(jobs[v["action"][0]]["points"], t["wrists"])
            if swap >= 0:
                ref[i] = 1-2*swap
    group = np.array([r["noun"] for r in truth])
    cells = np.array([cell(r) for r in truth])
    y = np.array([2*r["y"]-1 for r in truth])
    result, flags = {}, {}
    for key in MODELS:
        v = score(array(blind/f"{key}.npz"), y, group, cells, ref, located)
        result[key] = v
        flags[key] = gates(v)
        print(key, v["strata"]["full"])
        print(key, "N-E", v["effects"]["N-E"], flags[key])
    passed = all(all(g.values()) for g in flags.values())
    dump(out, dict(plan=PLAN, predictions=pin, seed=SEED, image_bytes=meta["bytes"],
                   groups=len(set(group)), size=len(truth), models=result, flags=flags,
                   advance=passed))
    print(out.resolve(), "advance", passed)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("paths", type=Path, nargs=4)
    p.add_argument("pin")
    p.add_argument("source")
    args = p.parse_args()
    run(*args.paths, args.pin, args.source)
