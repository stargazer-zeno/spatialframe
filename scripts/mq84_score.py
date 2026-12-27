"""Evaluate sealed MQ84 training interventions. No prompting, re-ranking or fitting.

python -B scripts/mq84_score.py MQ16 MQ58 MQ60 MQ61 MQ82 MQ83 BLIND RESULTS_JSON SEAL_SHA
"""
import argparse
from pathlib import Path

import numpy as np
from mq8_data import digest, dump
from mq61_score import array
from mq77_inputs import MODELS, seal
from mq77_policy import require
from mq83_score import targets, contrast, BLIND
from mq83_check import KEYS
from mq84_views import ARMS, PANELS, PLAN
import mq84_decode

PAIRS = ("LE", "NE", "EX", "LN", "LX", "NX")


def contrasts(pred, y, group):
    effects = {}
    for pair in PAIRS:
        a, b = (pred[k] for k in pair)
        effects[pair] = dict(contrast(a == y, b == y, group), changed=int(sum(a != b)))
    return effects


def panel(data, y, meta, ref=None):
    h = meta["hand"]
    idx = data["rows"]
    require(np.isin(y, (-1, 1)).all() and y.shape == h.shape, "answer alignment")
    np.testing.assert_array_equal(idx, np.flatnonzero(h != 0))
    np.testing.assert_array_equal(data["h"], h[idx])
    predictions = {k: data[k] for k in (*ARMS, "direct", "old")}
    for k in ARMS:
        require(np.isin(data[k], (-1, 0, 1)).all(), "bad prediction")
        np.testing.assert_array_equal(data[k][h == 0], data["old"][h == 0])
    group = meta["group"]

    def cell(mask):
        hit = {k: int(sum(mask & (a == y))) for k, a in predictions.items()}
        return dict(n=int(mask.sum()), groups=len(set(group[mask])), correct=hit)

    cells = {name: cell(mask) for name, mask in dict(full=np.ones(len(h), bool), pair=h != 0,
             rare=h == 1, usual=h == -1, fixed=h == 0).items()}
    agreement = {}
    for k in ARMS:
        a, b = data[k+"_views"].T
        joint = (a == b) & (a != 0)
        bad = data[k][idx] != y[idx]
        require(not np.any(joint & (a*h[idx] != data[k][idx])), "consensus")
        agreement[k] = dict(same=int(sum(joint)), same_wrong=int(sum(joint & bad)),
                            other_wrong=int(sum(~joint & bad)), unanswered=int(sum(data[k] == 0)))
    result = dict(cells=cells, agreement=agreement, contrasts=contrasts(predictions, y, group))
    if ref is not None:
        np.testing.assert_array_equal(ref["y"], y)
        np.testing.assert_array_equal(ref["noun"], group)
        result["action"] = {}
        for name, mask in (("matched", ref["ref"] != 0), ("strict", ref["strict"])):
            require(not np.any(mask & ((h == 0) | (ref["ref"] == 0))), "support")
            proxy = (y*ref["ref"])[mask]
            action = {k: (data[k]*h)[mask] for k in ARMS}
            result["action"][name] = dict(n=int(sum(mask)), aligned=int(sum(h[mask] == ref["ref"][mask])),
                correct={k: int(sum(a == proxy)) for k, a in action.items()},
                contrasts=contrasts(action, proxy, group[mask]))
    return result


def decision(panels):
    flags = {pair: all(panels[p][k]["contrasts"][pair]["ci"][0] > 0
                       for p in PANELS for k in MODELS) for pair in ("LE", "NE")}
    flags["action"] = all(panels["transfer"][k]["action"]["matched"]["contrasts"]["LE"]["net"] > 0
                          for k in MODELS)
    return dict(flags, advance=all(flags.values()))


def run(base, mid, last, old, prev, archive, blind, out, prediction_sha):
    info = seal(blind, prediction_sha)
    require(info["plan"] == PLAN and info["decoder"] == digest(Path(mq84_decode.__file__)), "reader")
    previous = archive/"blind"
    seal(previous, BLIND)
    seal(prev/"data/keys", KEYS)
    gold = targets(base, mid, last, old, previous)
    result = {}
    for p in PANELS:
        result[p] = {}
        meta = array(previous/f"{p}.npz")
        for k in MODELS:
            data = array(blind/f"{p}_{k}.npz")
            prior = array(previous/f"{p}_{k}.npz")
            np.testing.assert_array_equal(data["old"], prior["hand"])
            np.testing.assert_array_equal(data["direct"], prior["direct"])
            reference = array(prev/f"data/keys/{k}_score.npz") if p == "transfer" else None
            v = panel(data, gold[p], meta, reference)
            result[p][k] = v
            print(p, k, v["cells"]["full"])
            for pair in ("LE", "NE", "EX"):
                print(pair, v["contrasts"][pair])
    print(decision(result))
    dump(out, dict(plan=PLAN, predictions=prediction_sha, panels=result, flags=decision(result)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs=8)
    parser.add_argument("seal_sha")
    args = parser.parse_args()
    run(*args.paths, args.seal_sha)
