"""Audit MQ61 via raw pose and score archives, augmented SVD and fresh cluster draws.

python -B scripts/mq61_verify.py BASE ARCHIVE PRIOR MQ57 MQ58 MQ60 RESP ROOT NEW.json
ROOT contains input, fit and score. Does not require a GPU.
"""
import argparse
import math
from pathlib import Path

import numpy as np
from mq8_data import digest, dump, read, pair
from mq16_fit import load, require
from mq23_transfer import verify
from mq30_data import plan, decode
from mq39_inputs import rows
from mq61_score import array, DATA


def design(z):
    p = np.exp(z-z.max(axis=2, keepdims=True))
    odds = p[:, :, 8:].sum(2)/p[:, :, 6:8].sum(2)
    d = (z[:, 0]-z[:, 1])/2
    return np.column_stack((d-d.mean(axis=1, keepdims=True), .5*np.log(odds[:, 0]/odds[:, 1])))


def check_source(old, mid, new, train):
    poses = [load(p/"pose/joints.json") for p in (old, new)]
    gold = [load(old/"score/q8.json"), load(new/"panel/truth.json")]
    jobs = [load(mid/"geometry/jobs.json"), load(new/"pose/jobs.json")]
    a = load(old/"panel/rows.json")
    for j, (block, row, job) in enumerate(zip(train["block"], train["row"], train["job"], strict=True)):
        pose, g, item = poses[block][row], gold[block][row], jobs[block][job]
        w = np.asarray(pose["joints"][9:11])
        pts = w[w[:, 0].argsort(), :2]
        np.testing.assert_array_equal(pts, item["points"])
        truth = g["points"] if block else a[row]["points"][::1-2*g["left"]]
        dist = np.linalg.norm(pts[:, None]-np.asarray(truth)[None], axis=2)
        delta = dist[:, ::-1].trace()-dist.trace()
        require(abs(delta) > 1e-12 and np.sign(delta) == train["ref"][j] and
                train["h"][j] == np.sign(w[1, 0]-w[0, 0]) and train["y"][j] == 2*g["side"]-1
                and item["sha"] == train["sha"][j] == pose["sha"] and item["name"] == train["noun"][j]
                and train["conf"][j] == w[1, 2]-w[0, 2], "source identity")


def check_target(base, archive, prior, resp, test):
    cohort = rows(base, archive, prior, "full")
    for key in ("q4", "q8"):
        raw = {}
        for r in read(resp/key/"logits.jsonl"):
            raw[r["i"], r["view"]] = r["scores"]
        for j, (i, im, p, _) in enumerate(cohort):
            pts, left = pair(p, *im["size"])
            require(i == test["ids"][j] and test["h"][j] == (0 if left is None else 1-2*left), "axis")
            for c in (0, 1):
                np.testing.assert_array_equal(test[key+"_choice"][j, c], raw[i, "choice"+str(c)])
                if pts:
                    np.testing.assert_array_equal(test[key][j, c], raw[i, "act0_"+str(c)])
    for j, (i, im, p, _) in enumerate(cohort):
        scores = []
        for a in (0, 1):
            w, h = im["size"]
            def ok(q):
                return 0 <= q[0] < w and 0 <= q[1] < h and q[2] >= .5
            dense = [v[2] for v in p[91+21*a:112+21*a] if ok(v)]
            wrist = p[9+a]
            scores.append(math.fsum(dense)/len(dense) if len(dense) >= 5 else wrist[2] if ok(wrist) else 0.)
        require(abs(scores[1]-scores[0]-test["conf"][j]) < 1e-10, "candidate confidence")
        v = test["state"][j]
        if test["h"][j] == 0:
            require(v == (2 if min(scores) else np.sign(scores[1]-scores[0])), "fallback")
        else:
            require(v == 3, "paired")


def svd(x, y, h, ref, q):
    """Solve weighted least squares directly, including penalty as pseudo-observations."""
    scale = np.linalg.norm(x, axis=0)/np.sqrt(len(x))
    scale[scale < 1e-12] = 1.
    a = x/scale
    def solve(t, w):
        mat = np.vstack([a*np.sqrt(w[:, None]), np.sqrt(.1)*np.eye(a.shape[1])])
        return np.linalg.lstsq(mat, np.r_[np.sqrt(w)*t, np.zeros(a.shape[1])], rcond=None)[0]/scale
    unit = np.repeat(1/len(y), len(y))
    def mix(p):
        return np.where(ref > 0, p/sum(ref > 0), (1-p)/sum(ref < 0))
    t = y*ref
    params = dict(G=solve(t, mix(q)), E=solve(t, unit), U=solve(t, mix(.5)),
                  J=solve(y*h, unit), Y=solve(y, unit))
    loss = (x @ params["G"]-t)**2
    gap = max(loss[ref < 0].mean(), loss[ref > 0].mean())-loss @ mix(q)
    require(0 <= q <= 1 and abs(gap) < 1e-9, "dual optimality")
    return params


def replay(x, h, conf, par):
    def vote(v):
        return np.where(abs(v) <= 1e-12, 0, np.sign(v))
    p = {k: vote(x @ beta)*(h if k != "Y" else 1) for k, beta in par.items()}
    return dict(p, F=vote(x[:, -1])*h, P=vote(conf))


def compare(root, key, train, test):
    x = design(train[key])
    folder = root/"fit"
    src = array(folder/(key+"_source.npz"))
    dst = array(folder/(key+"_target.npz"))
    rec = load(folder/(key+"_fit.json"))
    err, done = [], np.zeros(len(x))
    for fold in rec["folds"]+[rec["full"]]:
        full = "noun" not in fold
        mask = train["noun"] == fold.get("noun", "")
        par = svd(x[~mask], *(train[k][~mask] for k in ("y", "h", "ref")), fold["mass"])
        ref = array(folder/(key+"_params.npz")) if full else fold["weights"]
        err.extend(float(np.max(abs(ref[k]-p))) for k, p in par.items())
        if full:
            break
        for k, votes in replay(x[mask], train["h"][mask], train["conf"][mask], par).items():
            np.testing.assert_array_equal(votes, src[k][mask])
        done[mask] += 1
    require((done == 1).all() and max(err) < 1e-8, "source folds")
    c = test[key+"_choice"]
    d = (c[:, 0, 1]+c[:, 1, 0]-c[:, 1, 1]-c[:, 0, 0])/2
    d = np.where(abs(d) > 1e-12, np.sign(d), 0)
    np.testing.assert_array_equal(d, dst["D"])
    preds = replay(design(test[key]), test["h"], test["conf"], par)
    for k, a in preds.items():
        for i, state in enumerate(test["state"]):
            v = state if abs(state) == 1 else d[i]
            if state == 3 and (k != "P" or a[i]):
                v = a[i]
            require(v == dst[k][i], "blind vote")
    return dict(max_error=max(err), fits=len(err), source=len(src)*len(x), target=len(dst)*len(d))


def intervals(y, pred, group, report, part):
    keys = sorted(set(group))
    rng = np.random.default_rng(20261226)
    draws = rng.choice(len(keys), (10000, len(keys)))
    den = np.array([(group == k).sum() for k in keys])[draws].sum(1)
    for k, gap in report["effects"][part].items():
        a = (pred["G"] == y).astype(int)-(pred[k] == y)
        delta = np.array([a[group == s].sum() for s in keys])[draws].sum(1)
        np.testing.assert_allclose(np.quantile(delta*100/den, [.025, .975]), gap["ci"], atol=1e-10, rtol=0)
        require(gap["gained"] == (a > 0).sum() and gap["hurt"] == (a < 0).sum(), "transitions")
    for k, v in pred.items():
        require(report["counts"][part][k]["correct"] == (v == y).sum(), "total")
    return len(report["effects"][part])


def run(base, archive, prior, old, mid, new, resp, root, out):
    for p in (root/"input", root/"fit"):
        verify(p, load(p/"seal.json")["files"])
    meta = load(root/"score/seal.json")
    require(meta["predictions"] == digest(root/"fit/seal.json"), "provenance")
    verify(root/"score", {"results.json": meta["results"]})
    train, test, hist = [array(root/"input"/(k+".npz")) for k in ("train", "target", "history")]
    check_source(old, mid, new, train)
    check_target(base, archive, prior, resp, test)
    _, idx, _, _ = plan(base)
    order = [idx[i]["id"] for i in test["ids"]]
    with (DATA/"train_gold.jsonl").open("rb") as f:
        answers = decode(f, set(order))
    y = np.array([answers[k] for k in order])
    result = load(root/"score/results.json")["models"]
    audit = {}
    for k, m in result.items():
        audit[k] = compare(root, k, train, test)
        src, dst = [array(root/"fit"/(k+"_"+label+".npz")) for label in ("source", "target")]
        dst.update({v: hist[k+"_"+v][:, 0] for v in ("H", "BBh")})
        n = intervals(train["y"], src, train["noun"], m["source"], "all")
        for name, mask in (("all", np.ones(len(y), bool)), ("pair", test["h"] != 0)):
            n += intervals(y[mask], {j: a[mask] for j, a in dst.items()}, test["cluster"][mask],
                           m["target"], name)
        audit[k]["intervals"] = n
    dump(out, audit)
    print(audit)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("base", "archive", "prior", "old", "mid", "new", "resp", "root", "out"):
        cli.add_argument(k, type=Path)
    run(**vars(cli.parse_args()))
