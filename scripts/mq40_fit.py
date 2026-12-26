"""Run MQ40 on sealed hand features and save both models before scoring.

Usage: python -B scripts/mq40_fit.py MQ16 MQ8 MQ28 MQ30_FIT NEW_DIR
Keep the fitted coefficients, masks and per-image predictions private.
"""
import argparse
from pathlib import Path

import numpy as np

from mq8_data import dump, digest
from mq16_fit import check_archive, load, require
from mq25_data import MODELS, SEED
from mq25_fit import input_views
from mq30_data import components, labels, plan, prior
from mq30_fit import identity
from mq34_joint import replay_hands, FIT, METHODS
from mq40_split import bins, masks, linear, joint, experiment, REPEATS


def code():
    root = Path(__file__).parent
    names = ("25_data", "34_joint", "34_stats", "34_views", "40_split", "40_fit", "40_score")
    return dict(base=identity(), ref=FIT, seed=SEED, repeats=REPEATS,
                protocol=digest(root.parent/"reports/mq40_transfer/protocol.md"),
                files={s: digest(root/("mq"+s+".py")) for s in names})


def design(public, idx, folds, parts, previous):
    hand = np.flatnonzero(parts == "hand")
    group = components(public, idx)[hand]
    cols = bins([public[i]["question"] for i in hand])
    ids, _, _, h = prior(previous, "q4", idx)
    index = np.searchsorted(hand, ids)
    require(np.array_equal(hand[index], ids) and cols["hold"].sum() == 239
            and cols["hold"][index].sum() == 177, "hand population")
    usable = np.zeros(len(hand), bool)
    usable[index] = h != 0
    spec = dict(hand=hand, groups=group, index=index, folds=folds[hand], h=h)
    for j, (axis, mask) in enumerate(cols.items()):
        spec[axis] = mask
        for b in (0, 1):
            spec[axis+str(b)] = masks(mask == b, group, spec["folds"], usable, 2*j+b)
    return spec


def run(source, archive, previous, fit, out):
    require(__debug__, "assertions required")
    initial = code()
    public, idx, folds, parts = plan(source)
    spec = design(public, idx, folds, parts, previous)
    hand, index, f = (spec[k] for k in ("hand", "index", "folds"))
    refs = {k: replay_hands(archive, previous, fit, public, idx, folds, k) for k in MODELS}
    out.mkdir()
    np.savez(out/"masks.npz", **spec)
    y = labels(idx, ("hand",))[hand]
    for key, model in MODELS.items():
        data = check_archive(source/model, model, load(source/"plan/seal.json")["files"]["public.jsonl"])
        x = input_views(data, public)[0][hand]
        ids, a, u, h = prior(previous, key, idx)
        require(np.array_equal(ids, hand[index]) and np.array_equal(spec["h"], h), "model rows")
        marker = index, a, u, h
        use = np.ones(len(y), bool)
        baseline, _ = linear(x, y, f, use, index)
        ref, _ = joint(baseline, y, f, use, marker)
        require(np.array_equal(ref, np.stack([refs[key][k] for k in METHODS])), "reference replay")
        pred = dict(reference=ref)
        for direction in ("hold0", "hold1", "role0", "role1"):
            target = spec[direction[:-1]] == int(direction[-1])
            pool = spec[direction]
            draws, params = experiment(x, y, f, pool, marker, target)
            pred.update({direction+"_"+k: v for k, v in draws.items()})
            np.savez(out/(key+"_"+direction+".npz"), **params)
            print(key, direction, "target, base, calibration", target[index].sum(),
                  pool[0].sum(), (pool[0, index] & (h != 0)).sum(), flush=True)
        np.savez(out/(key+".npz"), **pred)
    require(initial == code(), "source drift")
    dump(out/"seal.json", dict(code=initial, models=MODELS, methods=METHODS,
                               files={p.name: digest(p) for p in out.glob("*.npz")}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("source", "archive", "previous", "fit", "out"):
        parser.add_argument(k, type=Path)
    run(**vars(parser.parse_args()))
