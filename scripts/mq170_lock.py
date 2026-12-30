"""MQ170 freeze warning lists, original votes and archived costs without answers.

python -B scripts/mq170_lock.py RUNS NEW_FOLDER
The seal binds archive versions, per-item local arrays and aggregate coverage.
"""
import argparse
from pathlib import Path
import numpy as np
from mq8_data import dump, digest, read
from mq77_inputs import load, seal
from mq77_policy import require
from mq80_depth import controls
from mq80_recount import check as recount
from mq138_lock import early, REF, execute, TABLE, FIELDS
from mq150_data import array, run, same, sealed, MIRROR
from mq161_evidence import depth_bank
from mq167_lock import bind, frozen
from mq169_compat import CAP, MAPS, TRAIN, compare, find, summarize
from mq170_policy import policies, scale

REPORTS = Path(__file__).resolve().parents[1]/"reports"
PREVIOUS = "a198661cc98bde3d903c50ba38d7406288f9f1fad9e76d327693a1af076bb16b"


def signature():
    files = [Path(__file__).with_name(f"mq170_{name}.py") for name in ("lock", "policy")]
    files.append(REPORTS/"mq170_warning/protocol.md")
    return {f.name: digest(f) for f in files}


def roster(root):
    z = frozen(run(root, "167_semantic")/"blind", TRAIN)
    for k, v in bind(root).items():
        same(z[k], v)
    src = run(root, "138_integrated")
    d, rows, votes = sealed(src, MIRROR)
    costs = array(src/"blind/costs.npz")
    ref = early(run(root, "121_body"), REF)
    ix = ref["ids"].argsort()
    for k in ("ids", "sha", "part", "group"):
        same(ref[k][ix], z[k])
    fees = load(run(root, "122_lazy")/"tokenwork/table.json", TABLE)["rows"]
    a, c = execute("D", rows["D"], d, {k:v[ix] for k,v in ref.items()}, {r["i"]:r for r in fees})
    same(a, ref["D_vote"][ix])
    same(a, votes["D"])
    same(c, costs["D"])
    same(c[:, 0], np.full(609, 2))
    require(not c[:, 6:].any() and (c[:, 1:6] > 0).all(), "direct accounting")
    same(costs["Full"], z["cost"])
    same(votes["Full"], z["votes"])
    return z, a, c


def samples(root, z):
    ledger = depth_bank(root)
    base = run(root, "79_axis")
    rec = array(run(root, "80_depth")/"freeze/cues.npz")
    capture, files = find(base.glob("*_capture"), MAPS)
    lower, poses = find(root.glob("*_mq33_full/data"), CAP)
    require("raw.jsonl" in poses, "missing pose")
    src = read(lower/"raw.jsonl")
    raw = {r["sha"]:r for r in src}
    require(len(raw) == len(src) == 369, "pose coverage")
    requested = z["cost"][:, 7] == 2
    index = {k:i for i,k in enumerate(z["sha"])}
    live, data = [], {}
    for j, im in enumerate(load(base/"data/images.json")):
        key = im["sha"]
        i, row = index[key], raw[key]
        size, centers, _, h, pol = ledger[key]
        require(row["boxes"][0][2:] == im["size"] == size, "dimensions")
        name = f"maps/{j}.npy"
        require(name in files, "missing map")
        maps = np.load(capture/name, allow_pickle=False)
        b = controls(maps, centers)
        for k in ("camera", "C", "shift", "shift_delta", "count"):
            same(rec[k][j], b[k])
        for k, v in recount(maps, centers).items():
            same(b[k], v)
        obs = compare(maps, row["joints"][0], str(z["part"][i]), ledger[key])
        same(rec["mult"][j], h*pol)
        same(requested[i], bool(h*pol))
        if not requested[i]:
            continue
        live.append(obs)
        _, old, new, valid, _ = obs
        same(old, b["C"]*h)
        same(old, z["x"][i, 0])
        same(bool(old), z["kind"][i] == "depth")
        if old:
            same(z["votes"][i], [pol*old]*3)
            require(valid and i not in data, "invalid or duplicate pair")
            span, fallback = scale(maps)
            data[i] = dict(old=old, new=new, camera=b["camera"], scale=span, fallback=fallback,
                           count=b["count"], shift_delta=b["shift_delta"], vote=pol*old, map_id=j)
    previous = load(REPORTS/"mq169_external/compat.json", PREVIOUS)
    for k, rows in (("request", live), ("accepted", [r for r in live if r[1]])):
        require(summarize(rows) == previous[k]["all"], "prior agreement")
        for p in ("foot", "leg"):
            require(summarize([r for r in rows if r[0] == p]) == previous[k][p], "part")
    ix = np.flatnonzero(z["kind"] == "depth")
    same(sorted(data), ix)
    require(len(ix) == 64 and len(live) == requested.sum() == 67, "scope")
    return ix, {k:np.array([data[i][k] for i in ix]) for k in data[ix[0]]}


def lock(root, out):
    pin = signature()
    z, direct, fees = roster(root)
    ix, x = samples(root, z)
    x.update({k:z[k][ix] for k in ("ids", "source", "group", "sha", "fold", "part")})
    x.update(direct=direct[ix], fees=fees[ix], base=z["cost"].sum(0))
    flags, ties = policies(x)
    parts = {s: {p:int(sum(f & (x["part"] == p))) for p in ("foot", "leg")}
             for s, f in flags.items()}
    extra = dict(joint_windows=4*len(ix), shift_windows=4*int(x["count"].sum()),
                 normalized_fields=2*len(ix), scale_fallbacks=int(x["fallback"].sum()),
                 shift_missing=int(sum(x["count"] == 0)))
    coverage = dict(population=609, requested=67, accepted=len(ix), by_part=parts,
                    boundary_ties_and_kept=ties, extra=extra,
                    full_cost=dict(zip(FIELDS, x["base"].tolist())))
    require(pin == signature(), "source drift")
    out.mkdir()
    np.savez(out/"features.npz", **x)
    np.savez(out/"flags.npz", **flags)
    dump(out/"coverage.json", coverage)
    dump(out/"seal.json", dict(code=pin, train=TRAIN, responses=MIRROR, maps=MAPS, poses=CAP,
         files={n:digest(out/n) for n in ("features.npz","flags.npz","coverage.json")}))
    print(extra, digest(out/"seal.json"))


def frozen_lists(folder, pin):
    meta = seal(folder, pin)
    require(meta["code"] == signature() and meta["train"] == TRAIN and
            meta["responses"] == MIRROR and meta["maps"] == MAPS and meta["poses"] == CAP,
            "selection version")
    x = array(folder/"features.npz")
    flags = array(folder/"flags.npz")
    rebuilt, _ = policies(x)
    require(set(flags) == set(rebuilt), "incomplete rules")
    for k, mask in rebuilt.items():
        same(mask, flags[k])
    return x, flags


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    lock(a.root, a.out)
