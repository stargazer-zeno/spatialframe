"""Post hoc only. Separate reference mapping from optimization after scoring.

python -B scripts/mq61_audit.py BASE ROOT NEW.json
Reads sealed training answers and decisions. No refitting or policy changes.
"""
import argparse
from pathlib import Path
import numpy as np
from mq8_data import dump, digest
from mq16_fit import load, require
from mq23_transfer import verify
from mq30_data import plan
from mq46_pairs import pairs, aggregate
from mq61_score import read, effects, array


def constant(pred, h):
    """Counterfactual fixed order -1. Single and absent candidates keep their answer."""
    require(pred.shape == h.shape and np.isin(h, (-1, 0, 1)).all(), "mapping")
    return np.where(h == 1, -pred, pred)


def linked(pred, y, links):
    out = {}
    for key in ("change", "keep"):
        a, b, group = links[key].T
        require(len(a) and np.all((y[a] != y[b]) == (key == "change")), "links")
        out[key] = dict(pairs=len(a), prompts=len(set(group)), both={})
        for k, z in pred.items():
            ok = (z[a] == y[a]) & (z[b] == y[b])
            out[key]["both"][k] = dict(raw=int(ok.sum()), macro=float(aggregate(ok, group).mean()))
    return out


def study(p, y, h, clusters, links):
    mask = h != 0
    pred = {k: p[k] for k in ("D", "F", "G", "Y")}
    result = {}
    for name in ("G", "F"):
        a = pred[name]
        fixed = constant(a, h)
        pred[name+"_fixed"] = fixed
        gaps = effects(dict(G=a, fixed=fixed, direct=pred["D"]), y, clusters, np.ones(len(h), bool))
        result[name] = dict(fixed_correct=int((fixed == y).sum()), gaps=gaps)
        for k, ok in (("rare", h == 1), ("usual", h == -1)):
            result[name][k] = dict(n=int(ok.sum()), fixed=int(sum(ok & (fixed == y))),
                                   varying=int(sum(ok & (a == y))),
                                   fixed_like_Y=int(sum(ok & (fixed == pred["Y"]))))
    r = (pred["D"] == y)[mask]
    s = (pred["F"] == y)[mask]
    result["pair_D_F"] = dict(both=int(sum(s & r)), direct_only=int(sum(r & ~s)),
                              color_only=int(sum(~r & s)), neither=int(sum(~r & ~s)))
    result["same_text"] = linked(pred, y, links)
    return result


def run(base, root, out):
    meta = load(root/"score/seal.json")
    require(meta["predictions"] == digest(root/"fit/seal.json"), "prediction version")
    verify(root/"score", {"results.json": meta["results"]})
    _, test, _, y = read(base, root/"input", root/"fit")
    public, idx = plan(base)[:2]
    links = pairs(*[[s[i] for i in test["ids"]] for s in (public, idx)], y)
    require(len(links["change"]) == 14 and len(links["keep"]) == 54, "pair definitions")
    result = {}
    for key in ("q4", "q8"):
        p = array(root/"fit"/(key+"_target.npz"))
        result[key] = study(p, y, test["h"], test["cluster"], links)
        print(key, result[key]["F"], result[key]["pair_D_F"])
    dump(out, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("base", "root", "out"):
        parser.add_argument(k, type=Path)
    run(**vars(parser.parse_args()))
