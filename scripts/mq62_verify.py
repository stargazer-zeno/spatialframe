"""Independent Gram-space verification of MQ62 training and test decisions.

python -B scripts/mq62_verify.py fit MQ61 ROOT NEW.json
python -B scripts/mq62_verify.py score MQ61 ROOT NEW.json --target BASE Q4 Q8
The fit audit can run before the target captures are available.
"""
import argparse
from pathlib import Path
import numpy as np

from mq8_data import digest, dump, read
from mq16_fit import require, load
from mq23_transfer import verify
from mq30_data import plan, decode, DATA
from mq61_score import array
from mq62_fit import METHODS
from mq62_views import SOURCE


def vote(z):
    return np.where(abs(z) <= 1e-12, 0, np.sign(z))


def center(g):
    m = g.mean(0)
    b = g - m[:, None] - m[None, :] + m.mean()
    return b/np.diag(b).mean()


def rank_target(hat, response, t):
    """Project t into the leading fitted response, using the nonsymmetric dual."""
    val, vec = np.linalg.eig(response @ hat)
    j = np.argmax(val.real)
    require(abs(val[j].imag) < 1e-9 and val[j].real > 0 and
            np.max(abs(vec[:, j].imag)) < 1e-7, "complex leading eigenpair")
    u = vec[:, j].real
    v = hat @ u
    return u*((t @ v)/(u @ v)), val[j].real


def kernels(state, z):
    clean = state["clean"].astype(float)
    x = .5*clean.sum(1)
    a, b = state["tag"].astype(float).transpose(1, 0, 2)
    prob = np.exp(z-z.max(axis=2, keepdims=True))
    odds = prob[:, :, 8:].sum(2)/prob[:, :, 6:8].sum(2)
    margin = np.log(odds[:, 0]/odds[:, 1])
    return x, dict(K=(a-b) @ (a-b).T, S=np.outer(margin, margin), N=(a+b) @ (a+b).T)


def audit_fit(src, root, key):
    folder = root/"fit"
    out = array(folder/(key+"_held.npz"))
    record = load(folder/(key+"_fit.json"))
    states = array(root/"states"/(key+"_source.npz"))
    x, raw = kernels(states, src[key])
    ids = src["sha"]
    names = src["noun"]
    saved = array(folder/(key+"_folds.npz"))
    err, energy, count = [], [], 0
    for i, row in enumerate(record):
        noun = row["noun"]
        use = names != (noun or "")
        xx = x[use]
        mu = xx.mean(0)
        scale = np.sqrt(np.mean(np.sum((xx-mu)**2, axis=1)))
        a = (xx-mu)/scale
        inverse = np.linalg.inv(np.eye(len(a))+a @ a.T)
        hat = np.eye(len(a))-inverse
        t = (src["y"]*src["ref"])[use]
        shas = ids[use].tolist()
        order = sorted(range(len(t)), key=lambda j: (t[j], shas[j]))
        perm = np.empty(len(t), dtype=int)
        for side in (-1, 1):
            s = [j for j in order if t[j] == side]
            perm[s] = s[1:]+s[:1]
        aux = {k: center(g[use][:, use]) for k, g in raw.items()}
        aux["Q"] = aux["K"][perm][:, perm]
        labels = dict(A=t, J=(src["y"]*src["h"])[use], Y=src["y"][use])
        for k, gram in aux.items():
            labels[k], e = rank_target(hat, gram+np.outer(t, t), t)
            energy.append(float(abs(e-row["diagnostics"][k]["energy"])))
        head = a.T @ (inverse @ np.column_stack([labels[k] for k in METHODS]))
        weights = (array(folder/(key+"_params.npz")) if noun is None else
                   {k: saved[f"fold{i}_{k}"] for k in (*METHODS, "mu", "scale")})
        err.append(float(np.max(abs(head-np.column_stack([weights[k] for k in METHODS])))))
        np.testing.assert_allclose(mu, weights["mu"], rtol=0, atol=1e-10)
        np.testing.assert_allclose(scale, weights["scale"], rtol=0, atol=1e-10)
        if noun is not None:
            z = vote((x[~use]-mu) @ head / scale)
            for j, k in enumerate(METHODS):
                y = z[:, j] if k == "Y" else z[:, j]*src["h"][~use]
                np.testing.assert_array_equal(out[k][~use], y)
                count += len(y)
    require(len(err) == 51 and max(err) < 1e-7 and max(energy) < 1e-7 and
            count == len(METHODS)*198, "training audit")
    return dict(decisions=count, weights=len(err)*len(METHODS), coefficient_error=max(err),
                eigenvalues=len(energy), eigen_error=max(energy))


def target_votes(td, heads, states, logits):
    v = logits[:, :, 0]-logits[:, :, 1]
    d = vote((v[:, 1]-v[:, 0])/2)
    p = dict(D=d, B=np.where(abs(td["state"]) == 1, td["state"], d))
    clean = states.astype(float)
    for k in METHODS:
        intercept = heads["mu"] @ heads[k]
        z = vote(((clean @ heads[k]).mean(1)-intercept)/heads["scale"])
        p[k] = np.where(td["h"] == 0, p["B"], z if k == "Y" else z*td["h"])
    return p


def groups(groups, y, pred, table, part):
    keys = sorted(set(groups))
    picks = np.random.default_rng(20261226).choice(len(keys), size=(10000, len(keys)))
    den = np.array([sum(groups == k) for k in keys])[picks].sum(1)
    for k, old in table["gaps"][part].items():
        v = (pred["K"] == y).astype(int)-(pred[k] == y)
        num = np.array([v[groups == s].sum() for s in keys])[picks].sum(1)
        np.testing.assert_allclose(np.quantile(num*100/den, [.025, .975]), old["ci"], atol=1e-10, rtol=0)
        require(old["gained"] == sum(v == 1) and old["hurt"] == sum(v == -1), "pair wins")
    for k, p in pred.items():
        require(sum(p == y) == table["counts"][part][k]["correct"], "count")
    return len(table["gaps"][part])


def audit_score(prior, root, target, train):
    base, q4, q8 = target
    out = {}
    verify(root/"score", {"results.json": load(root/"score/seal.json")["results"]})
    for folder in ("predictions", "fit", "states"):
        verify(root/folder, load(root/folder/"seal.json")["files"])
    results = load(root/"score/results.json")["models"]
    td, hist = [array(prior/"input"/(s+".npz")) for s in ("target", "history")]
    order = [plan_row["id"] for plan_row in np.array(plan(base)[1], dtype=object)[td["ids"]]]
    with (DATA/"train_gold.jsonl").open("rb") as f:
        answers = decode(f, set(order))
    y = np.array([answers[k] for k in order])
    for k, capture in zip(("q4", "q8"), (q4, q8)):
        heads = array(root/"fit"/(k+"_params.npz"))
        p = array(root/"fit"/(k+"_held.npz"))
        source = array(root/"states"/(k+"_source.npz"))
        raw = source["logits"]
        p["D"] = vote(((raw[:, 0, 1]-raw[:, 0, 0])+(raw[:, 1, 0]-raw[:, 1, 1]))/2)
        n = groups(train["noun"], train["y"], p, results[k]["source"], "all")
        low = array(root/"states"/(k+"_low.npz"))
        hi = np.load(capture/"states.npy", allow_pickle=False)
        z = np.array([r["scores"] for r in read(capture/"scores.jsonl")])
        count = 0
        for mode, states, logits in (("low", low["clean"], low["logits"]), ("high", hi, z)):
            pred = target_votes(td, heads, states, logits)
            saved = array(root/"predictions"/(k+"_"+mode+".npz"))
            for name, a in pred.items():
                np.testing.assert_array_equal(a, saved[name])
                count += len(a)
            pred["F"] = array(prior/"fit"/(k+"_target.npz"))["F"]
            pred["Fstar"] = np.where(td["h"] != 0, pred["F"], pred["B"])
            pred.update({s: hist[k+"_"+s][:, 0] for s in ("H", "BBh")})
            for part, mask in (("all", np.ones(len(y), bool)), ("pair", td["h"] != 0)):
                n += groups(td["cluster"][mask], y[mask], {s: a[mask] for s, a in pred.items()},
                            results[k][mode], part)
        out[k] = dict(decisions=count, intervals=n)
    return out


def run(stage, prior, root, out, target=None):
    verify(prior/"input", {"seal.json": SOURCE})
    for p in (prior/"input", root/"fit", root/"states"):
        verify(p, load(p/"seal.json")["files"])
    train = array(prior/"input/train.npz")
    if stage == "fit":
        result = {}
        for k in ("q4", "q8"):
            result[k] = audit_fit(train, root, k)
            print(k, result[k], flush=True)
    else:
        result = audit_score(prior, root, target, train)
        print(result)
    dump(out, result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("fit", "score"))
    for k in ("prior", "root", "out"):
        cli.add_argument(k, type=Path)
    cli.add_argument("--target", nargs=3, type=Path)
    run(**vars(cli.parse_args()))
