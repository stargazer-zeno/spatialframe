"""Independent MQ162 check with explicit training features and augmented solves.

python -B scripts/mq162_verify.py TRAIN16 ROSTER PIN FIT KEY OUT
Recompute all training folds using original training labels only.
"""
import argparse
from pathlib import Path
import numpy as np
from mq8_data import dump, digest
from mq61_score import array
from mq77_policy import require, sign
from mq158_fit import MODELS
from mq160_kernel import archive
from mq160_score import labels
from mq162_fit import frozen
from mq162_roster import panel
from mq162_kernel import KEYS, EPS


def blocks(views, tr):
    """Return (training block, rectangular query block) after direct centering."""
    base = {}
    for tag in "IHRVT":
        x = views[tag]
        t = x[tr].astype(float)
        mean = t.mean(0)
        t -= mean
        scale = np.sqrt((t*t).sum(1).mean())
        t /= scale
        q = (x[~tr].astype(float)-mean)/scale
        base[tag] = t@t.T, q@t.T

    def pair(k):
        a, b = k
        den = np.mean(np.diag(a)**2)
        return (a+a**2/den)/2, (b+b**2/den)/2

    def avg(pairs):
        return tuple(np.mean(v, 0) for v in zip(*pairs, strict=True))

    result = {}
    for name in ("I", "T", "IH", "IHRV"):
        result[name] = avg([base[k] for k in name])
        result[name+"2"] = pair(result[name])
    result["separate"] = avg([pair(base[k]) for k in "IHRV"])
    return result


def augmented(a, cross, y):
    n = len(y)
    require(a.shape == (n, n) and cross.shape[1] == n and
            np.isin(y, (-1, 1)).all(), "augmented shapes")
    k = np.ones((n+1, n+1))
    k[:-1, :-1] = a
    k[np.diag_indices(n)] += 1
    k[-1, -1] = 0
    w = np.linalg.solve(k, np.r_[y, 0])
    return w, cross@w[:-1]+w[-1]


def verify(root, roster, pin, fit, key, out):
    frozen(fit, key, pin)
    d = panel(roster, pin)
    ids, branch = d["ids"], d["branch"]
    y = labels(root, np.arange(len(branch)))
    result = {}
    for j, m in enumerate(MODELS):
        raw, txt = archive(root, m)
        views = dict(zip("IHRVT", [*raw, txt], strict=True))
        score, act = array(fit/(m+".npz")), array(fit/(m+".actions.npz"))
        require(set(score) == set(act) == set(KEYS), "arm count")
        pred_err = coef_err = 0.
        for fold in range(4):
            tr = d["folds"] != fold
            saved = array(fit/f"{m}.{fold}.npz")
            for k, (a, b) in blocks(views, tr).items():
                coeff, z = augmented(a, b, y[tr])
                coef_err = max(coef_err, float(abs(coeff-saved[k]).max()))
                pred_err = max(pred_err, float(abs(z-score[k][~tr]).max()))
                np.testing.assert_array_equal(sign(z), sign(score[k][~tr]))
            print(m, fold, "augmented", pred_err, coef_err, flush=True)
        require(max(pred_err, coef_err) < EPS, "numeric mismatch")
        for k in score:
            z = score[k][ids]
            change = (abs(z) > 1e-12) & (branch[ids] == "direct")
            original = d["base"][:, j].copy()
            original[change] = np.sign(z[change])
            np.testing.assert_array_equal(original, act[k])
        result[m] = dict(n=len(y)*len(KEYS), actions=len(ids)*len(KEYS),
                         score_error=pred_err, dual_error=coef_err)
    dump(out, dict(verifier=digest(Path(__file__)), models=result, key=key, pin=pin))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "roster", "pin", "fit", "key", "out"):
        cli.add_argument(name, type=str if name in ("pin", "key") else Path)
    verify(**vars(cli.parse_args()))
