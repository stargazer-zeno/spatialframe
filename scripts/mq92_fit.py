"""Final-answer-only ridge diagnostic for mq92_score on the locked MQ91 folds.

No mismatched questions, held-out answers or supervised grounding labels are
used to fit a fold. All arms use the same split and an unpenalized intercept.
"""
import numpy as np
from mq77_policy import require, sign
from mq91_stats import compare

MODELS = ("E", "EC", "ECX", "ECM", "ECR", "ECG", "ECS")


def rotate(x, folds, parts):
    """One-place cyclic shift on panel order, separately by fold and part."""
    require(len(x) == len(folds) == len(parts), "rotation inputs")
    out = np.empty_like(x)
    for k in np.unique(folds):
        for part in np.unique(parts):
            pos = np.flatnonzero((folds == k) & (parts == part))
            require(len(pos) >= 2, "rotation needs two")
            out[pos] = np.roll(x[pos], 1)
    return out


def ridge(x, y, new):
    require(x.ndim == new.ndim == 2 and x.shape[1] == new.shape[1]
            and len(x) == len(y) and np.isin(y, [-1, 1]).all(), "training dimensions")
    center, scale = x.mean(0), x.std(0)
    scale[scale < 1e-12] = 1.
    z = (x-center)/scale
    mean = float(y.mean())
    w = np.linalg.solve(z.T @ z+np.eye(z.shape[1]), z.T @ (y-mean))
    pred = ((new-center)/scale) @ w+mean
    require(np.isfinite(pred).all(), "prediction")
    return pred, dict(center=center.tolist(), scale=scale.tolist(), weights=w.tolist(), intercept=mean)


def split(rows):
    from mq52_inputs import norm
    folds = [r["fold"] for r in rows]
    require(set(folds) == set(range(4)), "folds")
    for key in (lambda r: r["group"], lambda r: r["photo"]["sha"], lambda r: norm(r["question"])):
        seen = {}
        for r in rows:
            require(seen.setdefault(key(r), r["fold"]) == r["fold"], "split leakage")
    return np.array(folds)


def predict(values, y, folds, parts):
    """Build held-out predictions on the 435 paired training questions only."""
    features = {k: values[k] for k in "ECXMRG"}
    features["S"] = rotate(features["X"], folds, parts)
    result, params = {}, {}
    for k in MODELS:
        x = np.column_stack([features[name] for name in k])
        pred = np.full(len(y), np.nan)
        beta = []
        for fold in range(4):
            keep = folds != fold
            pred[~keep], coeff = ridge(x[keep], y[keep], x[~keep])
            beta.append(dict(fold=fold, fit=int(keep.sum()), held=int((~keep).sum()), **coeff))
        params[k], result[k] = beta, pred
    return result, params


def diagnostics(rows, strengths, y, group, pair, fallback):
    folds = split(rows)
    parts = np.array([r["part"] for r in rows])
    result, params = predict({k: v[pair] for k, v in strengths.items()}, y[pair], folds[pair], parts[pair])
    pred, detail = {}, {}
    for k, z in result.items():
        a = fallback.copy()
        a[pair] = sign(z)
        pred[k] = a
        detail[k] = dict(correct=int((a == y).sum()), pair=int((a[pair] == y[pair]).sum()),
                         tie_pairs=int((a[pair] == 0).sum()),
                         fold_correct=[int(((a == y) & pair & (folds == i)).sum()) for i in range(4)])
    controls = {k: compare(pred["ECX"][pair], a[pair], y[pair], group[pair])
                for k, a in pred.items() if k != "ECX"}
    return (dict(models=detail, paired_ECX_minus=controls,
                 all_lower_positive=all(row["lower_positive"] for row in controls.values()),
                 fold_sizes=np.bincount(folds[pair]).tolist()),
            dict(fits=params, held={k: z.tolist() for k, z in result.items()}))
