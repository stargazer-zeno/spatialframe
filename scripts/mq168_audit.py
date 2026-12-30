"""Audit MQ168 without reopening any native references.

python -B scripts/mq168_audit.py RUNS FIT PIN REPLAY REPLAY_PIN SCORE SCORE_PIN NEW.json
Verify the measured changes against historical shared errors. Write aggregates.
"""
import argparse
from pathlib import Path
import numpy as np
from mq8_data import digest, dump
from mq77_inputs import load, seal
from mq77_policy import require
from mq133_stats import bounds
from mq138_score import exact, holm
from mq145_pairs import MODELS, VIEWS, SEED, REPS
from mq150_data import run, array, same
from mq168_fit import REPORTS
from mq168_policy import METHODS, OTHERS
from mq168_replay import frozen, METRICS, PIN
from mq168_score import validate

PRIOR = "3665ae09869519833fdf8fdd7f8578238d7fae51c561b9984fb7bf90aed8640b"


def historical(root):
    folder = run(root, "147_score")/"score"
    hashes = load(folder/"seal.json", PRIOR)
    for k, v in hashes.items():
        require(digest(folder/k) == v, "old scoring receipt")
    old = load(folder/"results.json")
    require(old["receipt"] == PIN, "receipt binding")
    public = load(REPORTS/"mq149_full/results.json")
    for k in (*METRICS, "costs", "models"):
        require(old[k] == public[k], "public comparison")
    return old, load(folder/"traces.json")


def paired(delta, ids, primary=False):
    """Compare paired outcomes, retaining zero-gain groups in resampling."""
    require(len(delta) == len(ids) and len(delta) > 0 and delta.shape[1] == len(OTHERS),
            "contrasts")
    _, ix, sizes = np.unique(ids, return_inverse=True, return_counts=True)
    totals = np.zeros((len(sizes), len(OTHERS)), int)
    np.add.at(totals, ix, delta)
    ci = bounds(delta[:, :, None], ids)
    p = np.array([exact(d, ids) for d in delta.T])
    adj = holm(p)
    out = {}
    for j, k in enumerate(OTHERS):
        net = int(delta[:, j].sum())
        left = net-totals[:, j]
        out[k] = dict(ci=None if ci is None else ci[j][0], p=float(p[j]),
                      leave=[int(left.min()), int(left.max())],
                      positive_groups=int(sum(totals[:, j] > 0)),
                      negative_groups=int(sum(totals[:, j] < 0)))
        if primary:
            out[k]["holm"] = float(adj[j])
    return dict(groups=len(sizes), comparisons=out)


def slices(z):
    a = z["active"]
    by = dict(total=np.ones_like(a), measured=a, geometry=z["kind"]=="geometry",
              depth=z["kind"]=="depth", no_foot=a & (z["part"]!="foot"),
              no_up=a & (z["code"]!="up"))
    by.update({p:a & (z["part"]==p) for p in ("hand", "foot", "leg")})
    for c in sorted(set(z["code"][a])):
        by["code_"+c] = a & (z["code"] == c)
    for key in ("near", "question", "combined"):
        keep = ~z["seen_"+key]
        by["omit_"+key] = keep
        by["active_omit_"+key] = a & keep
    return by


def compare(rows, z, ok):
    delta = ok[:, :1].astype(int)-ok[:, 1:].astype(int)
    same(delta, np.repeat(delta[:, :, :1], 3, axis=2))
    groups = {k:np.array([r["groups"][k] for r in rows]) for k in VIEWS}
    result = {}
    for name, mask in slices(z).items():
        d = delta[mask, :, 0]
        rec = dict(n=len(d), correct={k:ok[mask, j].sum(0).tolist() for j,k in enumerate(METHODS)})
        rec["pairs"] = {k:dict(fixed=int(sum(x > 0)), harmed=int(sum(x < 0)),
                               net=int(x.sum()), changed=int(sum(x != 0)),
                               pp=round(100*float(x.mean()), 4) if len(d) else None)
                        for k,x in zip(OTHERS, d.T)}
        if len(d) and (name in ("total","measured","geometry","depth","no_foot","no_up",
                                "hand","foot","leg") or "omit" in name):
            out, cache = {}, {}
            for key in VIEWS if name in ("total","measured") else ("primary",):
                ids = tuple(groups[key][mask])
                main = name=="total" and key=="primary"
                if (ids,main) not in cache:
                    cache[ids,main] = paired(d, ids, primary=main)
                out[key] = cache[ids,main]
            rec["groups"] = out
        result[name] = rec
    return result


def joint(rows, ok, done):
    out = {}
    for i,k in enumerate(METHODS):
        missed = ~ok[:, i].any(1)
        wrong = missed & done[:, i].all(1)
        counts = dict(blank_by_model=(~done[:, i]).sum(0).tolist())
        for label, mask in (("unhit", missed), ("wrong", wrong)):
            counts[label] = int(sum(mask))
            counts[label+"_images"] = len({r["sha"] for r,b in zip(rows,mask) if b})
        out[k] = counts
    return out


def verify_measured(rows, z, panels, trace, metric, ok):
    """On complete shared binary decisions a changed letter reverses correctness."""
    same([r["sha"] for r in rows], [trace[r["uid"]]["sha"] for r in rows])
    live = z["active"]
    require(len(trace) == len(rows), "historical trace")
    base = np.array(["Full" not in trace[r["uid"]]["unhit"] for r in rows])
    same(base, ok[:, 0].any(1))
    for i in np.flatnonzero(live):
        hist = trace[rows[i]["uid"]]
        require(("Full" in hist["wrong"]) == (not base[i]), "historical blank")
        for j,k in enumerate(METHODS):
            responses = {panels[m][k]["original"][i]["prediction"] for m in MODELS}
            require(len(responses)==1 and responses <= {"A", "B"}, "tool votes")
            v = next(iter(responses))
            same(v, "B" if z["triples"][i, j, 2] == 1 else "A")
            changed = v != panels[MODELS[0]]["Full"]["original"][i]["prediction"]
            same(ok[i, j], [bool(base[i]) != changed]*3)
    print(metric, "checked shared binary answers", int(sum(live))*len(METHODS))


def main(root, fit, pin, replay, replay_pin, score, score_pin, out):
    require(not out.exists() and (SEED, REPS) == (17, 10000), "new report or seed")
    rows, z, files = frozen(fit, pin, replay, replay_pin)
    validate(rows, z, files)
    old, traces = historical(root)
    meta = seal(score, score_pin)
    require(meta["replay"] == replay_pin and old["reference"] == meta["reference"] and
            meta["code"] == digest(Path(__file__).with_name("mq168_score.py")), "score version")
    data = array(score/"outcomes.npz")
    official = load(score/"official.json")
    cov = load(replay/"coverage.json")
    same(cov["tools"], old["costs"]["tools"]["logical"]["Full"])
    for m in MODELS:
        same(cov["logical"][m], old["costs"]["models"][m]["by_arm"]["Full"])
    result = {}
    for k in METRICS:
        ok, done = data[k], data[k+"_answered"]
        verify_measured(rows, z, files, traces[k], k, ok)
        shared = joint(rows, ok, done)
        require(shared["Full"] == old[k]["shared"]["Full"], "shared counts")
        for j, arm in enumerate(METHODS):
            for t, m in enumerate(MODELS):
                same(ok[:, j, t].sum(), official[k][m][arm]["correct"])
            for key in ("unhit", "wrong"):
                same(shared["Full"][key]-shared[arm][key], ok[:, j, 0].sum()-ok[:, 0, 0].sum())
        result[k] = dict(shared=shared, official=official[k])
    same(data["original"][z["active"]], data["circular"][z["active"]])
    delta = lambda k: data[k][:, :1].astype(int)-data[k][:, 1:].astype(int)
    same(delta("original"), delta("circular"))
    result["sections"] = compare(rows, z, data["original"])
    result.update(models=MODELS, methods=METHODS, seed=SEED, repetitions=REPS)
    dump(out, result)
    for k in ("total", "measured", "geometry", "depth", "active_omit_question"):
        row = result["sections"][k]
        print(k, row["n"], row["correct"], row["pairs"]["ordered_s"])
    print("results", digest(out))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root","fit","pin","replay","replay_pin","score","score_pin","out"):
        p.add_argument(key, type=str if "pin" in key else Path)
    args = p.parse_args()
    main(args.root, args.fit, args.pin, args.replay, args.replay_pin, args.score, args.score_pin, args.out)
