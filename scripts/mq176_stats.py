"""Paired MQ176 training effects, used by mq176_score on frozen decisions.

The two prespecified red-versus-colour tests form one family. Only the 609
and 223 scopes receive resampling intervals. Diagnostic slices are counts.
"""
import numpy as np
from mq77_policy import require
from mq138_score import holm
from mq175_stats import grouped, SEED, REPS
from mq176_readout import MODELS, METHODS


def compare(pred, refs, truth, groups, inference):
    """Report changes in predictions even when neither side is correct."""
    good, was = pred == truth, refs == truth
    change = good.astype(int)-was
    answer = dict(changed=int((pred != refs).sum()), fixed=int((change > 0).sum()),
                  harmed=int((change < 0).sum()), net=int(change.sum()),
                  both_missed=int((~good & ~was).sum()))
    if inference:
        answer.update(grouped(change, groups, 1))
    return answer


def section(answer, truth, groups, inference=False):
    require(answer.shape == (len(groups), 2, len(METHODS)) and truth.shape == groups.shape and
            np.isin(answer, [-1, 0, 1]).all() and np.isin(truth, [-1, 1]).all(), "decision axes")
    rows = {}
    for j, model in enumerate(MODELS):
        z = answer[:, j]
        rows[model] = {}
        for i, key in enumerate(METHODS):
            pred = z[:, i]
            row = dict(correct=int(np.sum(pred == truth)), empty=int(np.sum(pred == 0)))
            for at, label in enumerate(("Full", "L")):
                if at != i:
                    row["vs_"+label] = compare(pred, z[:, at], truth, groups, inference)
            rows[model][key] = row
    hits = answer == truth[:, None, None]
    missed = ~hits.any(1)
    joint = {k: dict(missed=int(missed[:, i].sum()),
                     explicit_wrong=int((answer[:, :, i] == -truth[:, None]).all(1).sum()),
                     both_correct=int(hits[:, :, i].all(1).sum()))
             for i, k in enumerate(METHODS)}
    return dict(n=len(groups), groups=len(set(groups)), models=rows, joint=joint)


def warnings(pred, truth, flags):
    """All unresolved L responses count as errors. No flipping or tuning."""
    require(flags.shape == (len(pred), 3) and flags.dtype == bool, "flags")
    error = pred != truth
    rows = {}
    for k, z in zip(("L", "RB", "UV"), flags.T, strict=True):
        rows[k] = dict(marked=int(z.sum()), caught=int((z & error).sum()),
                       false_alarm=int((z & ~error).sum()), missed=int((~z & error).sum()))
    return rows


def evaluate(x, truth):
    v, active = x["answer"], x["ix"]
    require(v.shape == (609, 2, 7) and len(set(active)) == len(active) == 223
            and truth.shape == (609,) and len(set(x["group"])) == 484, "original roster")
    outside = np.ones(len(v), dtype=bool)
    outside[active] = False
    require(np.array_equal(v[:, :, 0], x["full"]) and
            (v[outside] == x["full"][outside, :, None]).all(), "intervention")
    scopes = dict(all=np.arange(len(v)), selected=active, unchanged=np.flatnonzero(outside))
    for part in ("hand", "foot", "leg"):
        scopes[part] = active[x["part"][active] == part]
    result = {k:section(v[ix], truth[ix], x["group"][ix], k in ("all", "selected"))
              for k, ix in scopes.items()}
    for j, model in enumerate(MODELS):
        require(result["all"]["models"][model]["Full"]["correct"] == (483, 488)[j],
                "historical score")
    family = [result["all"]["models"][key]["R"]["vs_L"] for key in MODELS]
    for r, adjusted in zip(family, holm([z["p"] for z in family]), strict=True):
        r["holm"] = float(adjusted)
    flags = {key:warnings(v[active, j, 1], truth[active], x["new_flags"][:, j])
             for j, key in enumerate(MODELS)}
    return dict(seed=SEED, resamples=REPS, primary="all.R.vs_L", scopes=result, warnings=flags)
