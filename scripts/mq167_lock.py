"""Freeze MQ167 measurements, Full decisions and splits without loading answers.

python -B scripts/mq167_lock.py RUNS NEW_FOLDER
Source panels stay local. Only coverage.json is for publication.
"""
import argparse
from pathlib import Path
import numpy as np
from mq8_data import digest, dump
from mq30_data import plan, components
from mq72_agent import execute, parse, RULES
from mq77_inputs import load, seal
from mq77_policy import require
from mq79_axis import stable
from mq79_prepare import parse as axis
from mq132_select import keys
from mq138_lock import BASE, FIELDS as COSTS
from mq150_data import run, MIRROR, same, sealed, array
from mq161_evidence import depth_bank
import mq167_policy as policy

REPORTS = Path(__file__).resolve().parents[1]/"reports"
NAMES = policy.NAMES


def signature():
    return {p.name: digest(p) for p in (Path(__file__), Path(policy.__file__),
            REPORTS/"mq166_preference/next.md", REPORTS/"mq167_semantic/protocol.md")}


def bind(root):
    src = run(root, "138_integrated")
    roster, routes, votes = sealed(src, MIRROR)
    q, idx, fold, part = plan(run(root, "16_body"))
    ids = roster["ids"]
    require(len(ids) == 609 and np.all(np.diff(ids) > 0) and 0 <= ids[0] <= ids[-1] < len(idx),
            "frame IDs")
    same(roster["part"], part[ids])
    same(roster["group"], components(q, idx)[ids])
    same(roster["prompt"], keys([q[i] for i in ids]))
    same(roster["sha"], [q[i]["sha"] for i in ids])
    same(roster["source"], [idx[i]["group"] for i in ids])
    require(len(set(roster["group"])) == 484 and len(set(roster["sha"])) == 609, "cohort")
    for k in ("sha", "group", "prompt", "source"):
        require(len(set(zip(roster[k], fold[ids]))) == len(set(roster[k])), k+" crosses folds")

    p = run(root, "124_measure")
    seal(p/"selected", seal(p/"blind", BASE)["selected"])
    z = array(p/"selected/measures.npz")
    ix = z["ids"].argsort()
    for k in ("ids", "sha", "part", "group"):
        same(z[k][ix], roster[k])
    rows = routes["Full"]
    kind = np.array([row["kind"] for row in rows])
    g, d = kind == "geometry", kind == "depth"
    active = g | d
    code = np.array([parse(q[i]["question"]) for i in ids])
    same(code, z["code"][ix])
    same(g, z["M"][ix] != 0)
    same([sum(g), sum(d), sum(g & (z["h"][ix] == 0)), sum(g & (code == "up"))], [150, 64, 2, 87])
    same(np.bincount(fold[ids[active]]), [44, 56, 49, 65])
    cost = array(src/"blind/costs.npz")["Full"]
    same(cost[:, 0], 2*np.isin(kind, ["original", "direct", "restored"]))
    for i, row in enumerate(rows):
        u = row["use"]
        same(cost[i, 6:], [u["frame"], u["depth"], bool(u["detector"]),
                            u["detector"], len(u["boxes"])])
    same(cost.sum(0)[[0, 6, 7, 8, 9, 10]], [574, 609, 134, 114, 142, 68])
    same(cost[active, 0], np.zeros(sum(active)))
    same(cost[d, 7], np.full(64, 2))

    x = np.zeros((len(ids), len(NAMES)), int)
    full = np.zeros((len(ids), 3), int)
    full[:, 0] = -1
    bank = depth_bank(root)
    for i in np.flatnonzero(active):
        j = ix[i]
        obs = z["obs"][j]
        x[i, 1:] = policy.geometric(obs)
        if g[i]:
            field, s = RULES[code[i]]
            v = execute(code[i], obs, strict=True)
            require(v == z["M"][j], "strict geometry")
        else:
            _, xy, raw, h, s = bank[roster["sha"][i]]
            _, pol, _ = axis(q[ids[i]]["question"])
            pair = routes["L"][i]
            require(code[i] == "depth" and s == pol and abs(s*h) == 1
                    and h == z["h"][j] == pair["order"] and pair["kind"] == "original",
                    "depth subject and polarity")
            same(xy, pair["xy"])
            field = "camera"
            x[i, 0] = int(stable(*raw))*h
            v = x[i, 0]*s
        c = NAMES.index(field)
        require(v == x[i, c]*s == rows[i]["vote"] and abs(v) == 1, "measure mismatch")
        full[i] = (c, s, v)
        same(votes["Full"][i], [v]*3)
    same(x[:, 0] != 0, d)
    same(np.count_nonzero(d & (full[:, 1] < 0)), 4)
    naive = policy.apply(x, tuple((j, 1) for j in range(x.shape[1])))
    same(naive[:, 2] != 0, active)
    return dict(roster, fold=fold[ids], code=code, kind=kind, active=active, x=x,
                full=full, naive=naive, votes=votes["Full"], cost=cost)


def lock(root, out):
    sig = signature()
    data = bind(root)
    out.mkdir()
    live = data["active"]
    cells = {}
    for k, rows, cols in policy.strata(data):
        counts = (data["x"][rows][:, cols] != 0).sum(0)
        cells[k] = dict(n=int(sum(rows)), groups=len(set(data["group"][rows])),
                        folds=np.bincount(data["fold"][rows], minlength=4).tolist(),
                        present={NAMES[j]: int(n) for j, n in zip(cols, counts)})
    require(sum(v["n"] for v in cells.values()) == sum(live), "strata cover")
    for f in range(4):
        data[f"tr{f}"], data[f"te{f}"] = policy.partition(data, f)
    cost = {k: dict(zip(COSTS, data["cost"][m].sum(0).tolist(), strict=True))
            for k, m in (("total", np.ones(len(live), bool)), ("active", live))}
    cov = dict(cells=cells, measured=int(sum(live)), groups=len(set(data["group"][live])),
               cost=cost, depth_negative=4, without_feet=int(sum(live & (data["part"] != "foot"))))
    np.savez(out/"features.npz", **data)
    dump(out/"coverage.json", cov)
    require(signature() == sig, "changed lock")
    dump(out/"seal.json", dict(code=sig, source=[BASE, MIRROR],
                                files={p.name: digest(p) for p in out.iterdir()}))
    print("verified", cov["measured"], "votes", cov["groups"], "groups", cost)
    print("sealed", digest(out/"seal.json"))


def frozen(out, pin):
    meta = seal(out, pin)
    require(meta["code"] == signature() and meta["source"] == [BASE, MIRROR]
            and set(meta["files"]) == {"features.npz", "coverage.json"}, "source version")
    return array(out/"features.npz")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("runs", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    lock(args.runs, args.out)
