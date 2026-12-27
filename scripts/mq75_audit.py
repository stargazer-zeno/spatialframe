"""Recompute the MQ75 counts and quantify geometry-only referral on training masks.

python -B scripts/mq75_audit.py FEATURES FIT BOXES SUMMARY NEW_JSON
Consumes local sealed evidence, outputs aggregate diagnostics.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from mq8_data import digest, dump
from mq75_data import read, require
import mq75_fit as model
import mq75_contact as tool


def tally(pred, y):
    both = y[:, 1] != 0
    hit = pred == y
    return dict(all_targets=int(hit[y != 0].sum()), both=int(hit[both].all(axis=1).sum()),
                neither=int((~hit[both]).all(axis=1).sum()),
                single=int(hit[~both, 0].sum()), ties=int((pred[y != 0] == 0).sum()))


def routing(y, forced, safe, alternatives):
    valid = y != 0
    auto = (safe != 0) & valid
    defer = valid & ~auto
    require(np.all(safe[auto] == forced[auto]), "changed decision")
    auto_correct = int((forced[auto] == y[auto]).sum())
    out = dict(accepted=int(auto.sum()), accepted_correct=auto_correct,
               deferred=int(defer.sum()), deferred_errors=int((forced[defer] != y[defer]).sum()),
               ceiling=auto_correct + int(defer.sum()), always=tally(forced, y))
    out["on_deferral"] = {}
    for name, pred in alternatives.items():
        hybrid = np.where(defer, pred, forced)
        out["on_deferral"][name] = dict(
            gains=int(((pred == y) & (forced != y) & defer).sum()),
            harms=int(((pred != y) & (forced == y) & defer).sum()),
            combined=tally(hybrid, y))
    return out


def audit(features, fit, boxes, summary, output):
    x, y, _, fold = read(features)
    for module, name, folder, field in ((model, "fit.npz", fit, "data"),
                                        (tool, "boxes.npz", boxes, "source")):
        meta = json.loads((folder / "seal.json").read_bytes())
        require(meta["code"] == digest(Path(module.__file__)) and
                meta["output"] == digest(folder / name) and
                meta[field] == digest(features / "seal.json"), "receipt")
    with np.load(fit / "fit.npz", allow_pickle=False) as data:
        weights = data["weights"]
    with np.load(boxes / "boxes.npz", allow_pickle=False) as data:
        bounds, order = data["bounds"], data["order"]
    expected = json.loads(summary.read_bytes())
    center = x[..., 0]
    mask, safe = tool.decide(x[..., 3], x[..., 4] ** 2, center)
    box, coarse = tool.decide(bounds[..., 0], bounds[..., 1], center)
    preds = {"C": np.sign(np.diff(center, axis=2)[:, :, 0]), "G": mask}
    for i, arm in enumerate(model.ARMS):
        scores = (x * weights[i, fold][:, None, None, :]).sum(axis=-1)
        gap = np.diff(scores, axis=2)[:, :, 0]
        preds[arm] = np.where(abs(gap) <= tool.TOL, 0, np.sign(gap))
    require({k: tally(p, y) for k, p in preds.items()} == expected["counts"], "recount")
    dual = y[:, 1] != 0
    costs = -center[dual] * 1920
    direct = costs[:, 0, 0] + costs[:, 1, 1]
    cross = costs[:, 0, 1] + costs[:, 1, 0]
    assignment = np.sign(direct - cross)
    require(int((assignment == y[dual, 0]).sum()) == expected["assignment_both"], "assignment")
    rev = dual & (order == 1)
    require(rev.sum() == 11, "reversed order")
    result = dict(replayed=sorted(preds), reversed_duals=int(rev.sum()),
                  reverse_both={k: tally(p[rev], y[rev])["both"] for k, p in preds.items()},
                  assignment_reverse=int((assignment[order[dual] == 1] == y[rev, 0]).sum()),
                  polygon=routing(y, mask, safe, {k: preds[k] for k in ("B", "X")}),
                  rectangle=routing(y, box, coarse, {}),
                  fine_better=int(((mask == y) & (box != y) & (y != 0)).sum()),
                  coarse_better=int(((mask != y) & (box == y) & (y != 0)).sum()),
                  disagree=int(((mask != box) & (y != 0)).sum()))
    # B and X use polygon features. Never treat them as rectangle-only fallbacks.
    dump(output, result)
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "fit", "boxes", "summary", "output"):
        parser.add_argument(k, type=Path)
    audit(**vars(parser.parse_args()))
