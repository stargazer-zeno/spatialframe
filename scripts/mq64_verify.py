"""Independently refit via a constrained block solve and verify MQ64 offline policies.

python -B scripts/mq64_verify.py BASE MQ61 MQ62 MQ63 ROOT NEW.json
Checks gates, costs, rankings, paired intervals and all predicted answers.
"""
import argparse
from pathlib import Path
import numpy as np
from mq8_data import dump, digest
from mq16_fit import require, load
from mq23_transfer import verify
from mq30_data import DATA, plan, decode
from mq61_score import array
from mq63_verify import ci


def kkt(x, v, target):
    """Solve the coupled primal constraints in the row basis, without projecting inputs."""
    n = len(x)
    basis = np.vstack((x, v))
    system = basis @ basis.T
    system[:n, :n] += np.eye(n)
    return np.linalg.solve(system, np.r_[target, np.zeros(n)]) @ basis


def refit(x, d):
    x = x.astype(float)
    raw = x.reshape(-1, x.shape[-1])
    mu = raw.mean(0)
    scale = np.linalg.norm(raw-mu)/np.sqrt(len(raw))
    x = (x-mu)/scale
    mean = (x[:, 0]+x[:, 1])*.5
    dif = (x[:, 0]-x[:, 1])*.5
    b = (d[:, 0]+d[:, 1])*.5
    y = b-b.mean()
    wrong = (x[:, 0]-x[np.arange(len(x))-1, 1])*.5
    model = dict(mu=mu, scale=scale, B=b.mean(), A=np.stack([np.polyfit(s, b, 1)[::-1] for s in d.T]),
                 P=kkt(mean, dif, y), S=kkt(mean, wrong, y), Y=kkt(mean, dif, y[np.arange(len(y))-1]))
    design = np.concatenate((x[:, 0], x[:, 1]))
    target = np.column_stack([np.tile(y, 2), (d.T-b).ravel()])
    left, val, right = np.linalg.svd(design, full_matrices=False)
    model["G"], model["D"] = ((right.T*(val/(val**2+2))) @ (left.T @ target)).T
    return model


def inferred(model, x, d):
    z = (x-model["mu"])/model["scale"]
    f = {k: d-(model["B"]+z @ model[k]) for k in "PGSY"}
    f.update(R=d, D=z @ model["D"], B=d-model["B"],
             A=d-(model["A"][:, 0]+d*model["A"][:, 1]))
    return f


def audit(root, key):
    source = array(root/"data"/(key+"_source.npz"))
    train = source["block"] == 0
    w = refit(source["x"][train], source["d"][train])
    saved = array(root/"plan"/(key+"_model.npz"))
    for k in saved:
        np.testing.assert_allclose(saved[k], w[k], atol=1e-9, rtol=1e-9)
    d = source["d"][~train]
    bank = inferred(w, source["x"][~train], d)
    check = array(root/"plan"/(key+"_cal.npz"))
    for k, z in bank.items():
        bank[k] = z-d+d.mean(1)[:, None]
        np.testing.assert_allclose(check[k], bank[k].T, atol=1e-10, rtol=0)
    return w, bank


def check_mode(root, key, mode, y, td, base, f, model, bank, rec):
    stem = key+"_"+mode+".npz"
    data = array(root/"data"/stem)
    policy = array(root/"plan"/stem)
    decisions = array(root/"predictions"/stem)
    n = len(data["j"])
    j = np.array([int(s, 16) & 1 if mode == "hash" else int(mode == "blue") for s in data["sha"]])
    np.testing.assert_array_equal(j, data["j"])
    pairs = array(root/"data"/(key+"_held.npz"))["d"]
    np.testing.assert_array_equal(data["d"], pairs[np.arange(n), j])
    other = np.repeat(data["x"][:, None, :], 2, 1)
    raw = inferred(model, other, np.repeat(data["d"][:, None], 2, 1))
    raw.update(Z=raw["P"], H=raw["P"])
    main = {"F": f, "base": base["B"], "raw": base["D"]}
    dual = td["h"] != 0
    for k, both in raw.items():
        val = both[np.arange(n), j]
        z = val * (-1.)**j
        np.testing.assert_allclose(z, policy[k], atol=1e-9, rtol=0)
        if k in bank:
            rmse = np.mean((z-(pairs[:, 0]-pairs[:, 1])*.5)**2)**.5
            np.testing.assert_allclose(rmse, rec["residual"][k]["target"], atol=1e-10)
        prob = np.zeros(n)
        if k not in "RHZ":
            prob = np.array([np.mean((value-bank[k][:, idx])*value <= 0) if abs(value) > 1e-12
                             else 1. for idx, value in zip(j, val)])
        if k == "P":
            np.testing.assert_array_equal(prob, policy["risk"])
        if k == "Z":
            order = np.arange(n)
            np.random.default_rng(20261226).shuffle(order)
        else:
            order = sorted(range(n), key=lambda i: (-prob[i], abs(val[i]), data["sha"][i]))
        np.testing.assert_array_equal(policy[k+"_rank"][order], np.arange(n))
        budgets = [0, 23, 46, 92, 184]+(["online"] if k == "P" else [])
        for b in budgets:
            q = np.zeros(n, bool)
            if b == "online":
                q = prob >= .1
            else:
                q[order[:b]] = True
            label = k+str(b)
            side = base["B"].copy()
            v = np.where(abs(z) <= 1e-12, 0, np.sign(z))*td["h"][dual]
            side[dual] = np.where(q, f[dual], v)
            np.testing.assert_array_equal(side, decisions[label])
            require(rec["rows"][label][2] == int(sum(q))+214, "cost")
            if b == 46 or b == "online":
                main[label if b == "online" else k] = side
    for k, x in decisions.items():
        if k in ("F", "raw", "base"):
            np.testing.assert_array_equal(x, main[k])
        c, diff, _, gain, hurt, missing = rec["rows"][k]
        require([c, diff, gain, hurt, missing] == [sum(x == y), sum(x != f),
                sum((x == y) & (f != y)), sum((x != y) & (f == y)), sum(x == 0)], "counts")
    gaps = {k[3:]: value for k, value in rec["gaps"].items()}
    return ci(td["cluster"], y, main, "P", gaps)


def run(base, prior, direct, capture, root, out):
    for stage in ("data", "plan", "predictions", "score"):
        p = root/stage
        verify(p, load(p/"seal.json")["files"])
    require(load(root/"score/seal.json")["predictions"] == digest(root/"predictions/seal.json"),
            "score version")
    td = array(prior/"input/target.npz")
    idx = plan(base)[1]
    ids = [idx[i]["id"] for i in td["ids"]]
    with (DATA/"train_gold.jsonl").open("rb") as stream:
        labels = decode(stream, set(ids))
    y = np.array([labels[k] for k in ids])
    summary = load(root/"score/results.json")
    result = {}
    for key in ("q4", "q8"):
        v = summary["models"][key]
        direct_pred = array(direct/"predictions"/(key+"_high.npz"))
        f = array(capture/"predictions"/(key+"_side.npz"))["F"]
        model, bank = audit(root, key)
        count = sum(check_mode(root, key, m, y, td, direct_pred, f, model, bank, v[m])
                    for m in ("red", "blue", "hash"))
        r, e = v["hash"]["rows"], v["hash"]["residual"]
        passed = (min(r[t+"46"][1] for t in "RAGDZ") > r["P46"][1] and
                  min(r[t+"46"][1] for t in "BSYH") >= r["P46"][1] and
                  all(v[m]["rows"]["P46"][1] <= min(v[m]["rows"][t+"46"][1] for t in "RG")
                      for m in ("red", "blue")) and r["P46"][0] >= max(r[t+"46"][0] for t in "RG")
                  and v["hash"]["gaps"]["vs_F"]["ci"][0] >= -2 and
                  e["P"]["target"] < min(e[t]["target"] for t in "BY"))
        require(passed == all(summary["checks"][key].values()), "gate")
        result[key] = dict(decisions=len(r)*3*len(y), intervals=count, schedules=30,
                           passed=bool(passed), parameters=len(model))
        print(key, result[key])
    require(all(v["passed"] for v in result.values()) == summary["advance"], "joint decision")
    dump(out, result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("base", "prior", "direct", "capture", "root", "out"):
        cli.add_argument(k, type=Path)
    run(**vars(cli.parse_args()))
