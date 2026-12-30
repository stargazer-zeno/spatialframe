"""Seal MQ166 cross-fitted preferences and controls before loading QA answers.

python -B scripts/mq166_lock.py RUNS NEW_FOLDER
Retain per-image inputs, fitted parameters and all simulated actions locally.
"""
import argparse
from pathlib import Path
import numpy as np
from mq8_data import digest, dump
from mq30_data import components, plan
from mq77_inputs import MODELS, load, seal
from mq77_policy import require, sign
from mq132_select import keys
from mq138_score import sealed
from mq150_data import MIRROR, run, same, array
from mq159_data import COLOR
import mq166_policy as policy

REPORT = Path(__file__).resolve().parents[1]/"reports/mq166_preference"
SIZES = {"q4": ([75, 80, 75, 58], [16, 18, 16, 15]), "q8": ([81, 81, 85, 68], [34, 19, 26, 22])}


def signature():
    paths = [Path(__file__), Path(policy.__file__), REPORT/"protocol.md",
             REPORT.parent/"mq165_coupling/next.md"]
    return {p.name: digest(p) for p in paths}


def bind(root):
    src = run(root, "138_integrated")
    roster, routes, votes = sealed(src, MIRROR)
    public, idx, fold, part = plan(run(root, "16_body"))
    ids = roster["ids"]
    require(len(ids) == 609 and np.all(np.diff(ids) > 0) and 0 <= ids[0] <= ids[-1] < len(idx),
            "original roster")
    same(roster["sha"], [public[i]["sha"] for i in ids])
    same(roster["part"], part[ids])
    same(roster["source"], [idx[i]["group"] for i in ids])
    same(roster["prompt"], keys([public[i] for i in ids]))
    same(roster["group"], components(public, idx)[ids])
    require(len(set(roster["group"])) == 484 and len(set(roster["sha"])) == 609, "group count")
    for key in ("group", "sha", "source", "prompt"):
        a = roster[key]
        require(len(set(zip(a, fold[ids]))) == len(set(a)), key+" spans folds")
    rows = routes["Full"]
    kind = np.array([r["kind"] for r in rows])
    tool = np.array([r["vote"] for r in rows])
    branch = kind == "original"
    cost = array(src/"blind/costs.npz")["Full"][:, 0]
    same(cost, 2*np.isin(kind, ["original", "direct", "restored"]))
    require(sum(cost) == 574 and sum(branch) == 223, "model input accounting")
    bank = run(root, "69_agent")/"data"
    files = load(bank/"seal.json", COLOR)["files"]

    def read(name):
        require(digest(bank/name) == files[name], "response version")
        return array(bank/name)

    meta = read("meta.npz")
    ix = np.argsort(meta["ids"])
    for k in ("ids", "part", "group"):
        same(meta[k][ix], roster[k])
    order = np.array([r["order"] if r["kind"] == "original" else 0 for r in routes["L"]])
    dual = order != 0
    teacher = dual & np.isin(kind, ["geometry", "depth"])
    same(dual, teacher | branch)
    same([sum(teacher & (kind == k)) for k in ("geometry", "depth")], [148, 64])
    require(np.isin(tool[teacher], [-1, 1]).all() and not tool[branch].any(), "teacher type")
    for j, m in enumerate(MODELS):
        obs = read(m+"_mirror.npz")
        h = obs["h"][ix]
        same(order, h)
        direct = obs["direct"][ix]
        mark = obs["screen"][ix]*h[:, None]
        a, d, base = [votes[k][:, j] for k in ("L", "D", "Full")]
        same(sign(direct.mean(1)), d)
        same(sign(mark[dual].mean(1)), a[dual])
        same(base[branch], a[branch])
        same(base[teacher], tool[teacher])
        require(np.isin([a, d, base], [-1, 1]).all(), "unexpected abstention")
        conflict = a*d == -1
        z = dict(roster, h=h, fold=fold[ids], mark=mark, direct=direct, a=a, d=d, base=base,
                 branch=branch, teacher=teacher, kind=kind, tool=tool, cost=cost,
                 teach=teacher & conflict, test=branch & conflict)
        for sizes, key in zip(SIZES[m], ("teach", "test")):
            same([sum(z[key] & ((z["fold"] != f) if key == "teach" else (z["fold"] == f)))
                  for f in range(4)], sizes)
        yield m, z


def lock(root, out):
    code = signature()
    out.mkdir()
    info = {}
    for j, (m, z) in enumerate(bind(root)):
        votes, sims, details, folds = policy.blind(z, j)
        changes = {k: int(sum(v != z["base"])) for k, v in votes.items()}
        require(changes["weak"] == changes["random"] == changes["quota"], "matched counts")
        for k, v in votes.items():
            same(v[~z["test"]], z["base"][~z["test"]])
        np.savez(out/(m+".npz"), **z)
        np.savez(out/(m+"_votes.npz"), **votes)
        np.savez_compressed(out/(m+"_fit.npz"), **details)
        np.savez_compressed(out/(m+"_sim.npz"), **sims)
        summary = dict(folds=folds, changes=changes, inputs=dict(Full=574, augmented=1020))
        for key in ("teacher", "teach", "branch", "test"):
            use = z[key]
            summary[key] = dict(n=int(sum(use)), groups=len(set(z["group"][use])),
                                by_part={p: int(sum(use & (z["part"] == p))) for p in
                                         ("hand", "foot", "leg")})
        info[m] = summary
        print(m, changes, "teaching", summary["teach"], "target", summary["test"])
    require(code == signature() and len(list(out.iterdir())) == 8, "lock integrity")
    dump(out/"coverage.json", info)
    dump(out/"seal.json", dict(code=code, evidence=[COLOR, MIRROR], seed=policy.SEED,
                                files={p.name: digest(p) for p in out.iterdir()}))
    print("sealed", digest(out/"seal.json"))


def frozen(folder, pin):
    info = seal(folder, pin)
    require(info["code"] == signature() and info["evidence"] == [COLOR, MIRROR]
            and len(info["files"]) == 9, "blind version")
    return load(folder/"coverage.json")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("runs", type=Path)
    cli.add_argument("folder", type=Path)
    args = cli.parse_args()
    lock(args.runs, args.folder)
