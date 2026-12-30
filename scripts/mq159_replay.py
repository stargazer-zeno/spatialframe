"""Check MQ159 nested kernel equations, flipped-label gate replay and actions.

python -B scripts/mq159_replay.py TRAIN16 FULL_INPUTS COLOR_INPUTS FIT158 PIN158 FIT PIN OUT
The check uses NumPy only. It never refits or writes to the upstream archive.
"""
import argparse
from pathlib import Path

import numpy as np

from mq8_data import digest, dump
from mq16_fit import load, require, MODES
from mq158_fit import MODELS, ORDER
from mq158_replay import gram_cache, matrices
from mq159_data import signature, inputs, HEADS, COLOR, PINS
from mq159_gate import POLICIES, review


def verified(fit, key, prior_key):
    require(digest(fit/"seal.json") == key, "fit hash")
    meta = load(fit/"seal.json")
    require(meta["prior"] == prior_key and meta["code"] == signature() and meta["colors"] == COLOR
            and meta["full"] == PINS and tuple(meta["policies"]) == POLICIES
            and tuple(meta["heads"]) == HEADS, "provenance")
    files = {f"{m}.{f}.{s}" for m in MODELS for f in range(4) for s in ("json", "npz")}
    require(meta["files"].keys() == files, "file inventory")
    for item in files:
        require(digest(fit/item) == meta["files"][item], "fold artifact "+item)
    return meta


def check_dual(view_cache, folds, y, outer, saved):
    """Build the check Gram on all images with training-only centers and norms."""
    defect, err = 0., 0.
    merged = np.full((len(y), len(HEADS)), np.nan)
    for inner in range(4):
        if inner == outer:
            continue
        tr = (folds != outer) & (folds != inner)
        va = folds == inner
        kernels = matrices(view_cache, tr)
        state = saved["coef"+str(inner)]
        require(state.shape == (len(HEADS), 537) and np.isfinite(state).all(), "coef")
        for i, name in enumerate(HEADS):
            w, b = state[i, :-1], state[i, -1]
            pred = kernels[name][:, tr]@w+b
            defect = max(defect, float(abs(pred[tr]+w-y[tr]).max()))
            err = max(err, abs(float(w.sum() if name in ("multi2", "native", "split2") else b)))
            merged[va, i] = pred[va]
    scores = saved["inner"]
    diff = abs(merged[folds != outer]-scores)
    require(scores.shape == (804, len(HEADS)) and np.isfinite(diff).all()
            and max(defect, err, diff.max()) < 1.e-8, "kernel replay")
    np.testing.assert_array_equal(np.sign(merged[folds != outer]), np.sign(scores))
    return merged, [defect, err, float(diff.max())]


def independent(colors, matrix):
    """Alternative construction from the two color observations and signed supports."""
    u, v = colors.T
    a = (u+v)*.5
    cols = dict(zip(HEADS, matrix.T, strict=True))
    b = cols["multi2"]
    d = np.sign(b)
    basic = [abs(b), abs(a), abs(u-v)/2]
    designs = {"constant": [], "proposal": basic[:1], "incumbent": basic[1:2],
               "pair": basic[:2], "confidence": basic}
    for k in ("native", "mirror", "split2", "axis_X", "P", "body"):
        designs[k] = basic + [d*cols[k]]
    designs.update(magnitude=basic+[abs(cols["body"])],
                   contrast=basic+[d*cols["body"]-d*cols["axis_X"]])
    return a, b, {k: np.stack([np.ones(len(b)), *v], axis=1) for k, v in designs.items()}


def gate_check(c, m, y, valid_c, valid_m, saved, log):
    a, b, x = independent(c, m)
    u, v, z = independent(valid_c, valid_m)
    use = a*b < 0
    gains = (np.sign(b[use]) == y[use]).astype(float) - (np.sign(a[use]) == y[use])
    require(int(use.sum()) == log["n"] and int((gains == 1).sum()) == log["fixes"], "gains")
    scores = np.zeros((len(u), len(POLICIES)))
    if len(gains):
        for j, k in enumerate(POLICIES):
            fit = x[k][use].copy()
            mu, sd = fit[:, 1:].mean(0), fit[:, 1:].std(0)
            sd[sd < 1e-12] = 1
            fit[:, 1:] = (fit[:, 1:]-mu)/sd
            test = z[k].copy()
            test[:, 1:] = (test[:, 1:]-mu)/sd
            # Solve an augmented least-squares problem instead of a Gram system.
            augmented = np.vstack((fit, np.eye(fit.shape[1])[1:]))
            sol = np.linalg.lstsq(augmented, np.r_[gains, np.zeros(len(mu))], rcond=None)[0]
            params = log["states"][k]
            np.testing.assert_allclose(np.r_[sol, mu, sd],
                                       np.r_[params["intercept"], params["weight"],
                                             params["mu"], params["scale"]], rtol=1e-8, atol=1e-8)
            scores[:, j] = test@sol
            if k == "constant":
                scores[:, j] = gains.sum()/len(gains)
    np.testing.assert_allclose(scores, saved["estimates"], rtol=0, atol=1e-8)
    decisions = (scores > 0) & ((u*v) < 0)[:, None]
    np.testing.assert_array_equal(decisions, saved["action"])
    return float(abs(scores-saved["estimates"]).max())


def verify(root, full, colors, prior, pin, fit, key, out):
    meta = verified(fit, key, pin)
    y, f, archive, panel, pairs, outer, upstream = inputs(root, full, colors, prior, pin)
    require(meta["models"] == upstream, "feature metadata")
    active_ids = panel["ids"][panel["active"]]
    report = {}
    for model, name in MODELS.items():
        h = archive[name][0]
        cache = gram_cache(h[[MODES.index(k) for k in ORDER], :, 1].astype(float))
        checks = []
        for hold in range(4):
            test = f[active_ids] == hold
            tr_ids = active_ids[~test]
            perturbed = np.where(f == hold, -y, y)
            require(np.array_equal(perturbed[tr_ids], y[tr_ids]), "outer contamination")
            log = load(fit/f"{model}.{hold}.json")
            with np.load(fit/f"{model}.{hold}.npz") as saved:
                inner, err = check_dual(cache, f, perturbed, hold, saved)
                valid_c = pairs[model][test]
                valid_m = outer[model][test]
                # Rebuild the training input, including the row mapping, with reversed outer labels.
                fold_index = np.flatnonzero(f != hold)
                pos = np.searchsorted(fold_index, tr_ids)
                val, rec = review(pairs[model][~test], saved["inner"][pos], perturbed[tr_ids],
                                  valid_c, valid_m)
                require(rec == log, "gate changed with flipped outer labels")
                np.testing.assert_allclose(val, saved["estimates"], rtol=0, atol=1e-12)
                alt = gate_check(pairs[model][~test], inner[tr_ids], perturbed[tr_ids],
                                 valid_c, valid_m, saved, log)
                checks.append([*err, alt])
        report[model] = dict(inner_signs=4*804*len(HEADS),
                             actions=len(active_ids)*len(POLICIES), flipped_outer_checks=4,
                             max_abs=dict(zip(("normal", "intercept", "score", "gate"),
                                              np.max(checks, 0).tolist(), strict=True)))
        print(model, report[model], flush=True)
    dump(out, dict(fit=key, verifier=digest(Path(__file__)), models=report))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "full", "colors", "prior", "pin", "fit", "key", "out"):
        ap.add_argument(arg, type=str if arg in ("pin", "key") else Path)
    verify(**vars(ap.parse_args()))
