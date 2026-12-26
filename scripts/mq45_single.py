"""Post hoc MQ45 single-order control and direct primal verification.

python -B scripts/mq45_single.py MQ16 MQ45_RUN NEW
Writes private matched margins and a separate summary. No model forwards.
"""
import argparse
from pathlib import Path
import numpy as np

from mq8_data import digest, dump
from mq16_fit import check_archive, load, require
from mq23_transfer import verify
from mq25_fit import input_views
from mq25_heads import affine, apply
from mq45_domain import (MODELS, REPEATS, SEED, POOLS, FOLDS, PARTS, LOWER, plan, labels,
                         components, bootstrap, effect, sample, sign)


def gap(hand, delta, groups):
    weights, cluster = bootstrap(groups)
    def mean(mask):
        n = weights @ np.bincount(cluster, weights=mask.astype(float))
        require((n > 0).all(), "empty bootstrap group")
        total = weights @ np.bincount(cluster, weights=mask*delta)
        return total/n
    spread = mean(hand)-mean(~hand)
    return dict(points=float(100*(delta[hand].mean()-delta[~hand].mean())),
                ci=(100*np.quantile(spread, [.025, .975])).tolist())


def contrast(single, text, hand, y, groups):
    a, b = [(sign(z) == y[:, None]).mean(1) for z in (single, text)]
    stats = {}
    for name, mask in zip(POOLS, (hand, ~hand)):
        stats[name] = dict(image=float(a[mask].sum()), text=float(b[mask].sum()),
                           diff=effect(*bootstrap(groups[mask]), a[mask], b[mask]))
    stats["gap"] = gap(hand, a-b, groups)
    return stats


def compare(x, text, hand, y, fold, draws, historical):
    single = np.full((len(y), REPEATS), np.nan)
    base = np.full_like(single, np.nan)
    for k in FOLDS:
        schedule = sample(fold, hand, y, k)
        for name, mask in zip(POOLS, (hand, ~hand)):
            batch = draws[f"{k}_{name}"]
            require(np.array_equal(batch, schedule[name]), "sample mismatch")
            test = np.flatnonzero(mask & (fold == k))
            for j, train in enumerate(batch):
                require(not np.intersect1d(test, train).size, "overlap")
                def project(z):
                    w = affine(z[train], y[train, None])
                    return apply(z[test], w)[..., 0].mean(1)
                original = project(x)
                base[test, j] = project(text)
                for key, v in ((name, original), ("text_"+name, base[test, j])):
                    np.testing.assert_allclose(v, historical[key][test, j], rtol=0, atol=1e-9)
                single[test, j] = project(x[:, [0, 0]])
        print("verified fold", k, flush=True)
    require(np.isfinite(single).all() and np.isfinite(base).all(), "missing rows")
    return single, base


def run(source, prior, out):
    meta = load(prior/"seal.json")
    require(meta["code"] == digest(Path(__file__).with_name("mq45_domain.py"))
            and (meta["repeats"], meta["seed"]) == (REPEATS, SEED), "version")
    verify(prior, meta["files"])
    rows, idx, folds, parts = plan(source)
    ids = np.flatnonzero(np.isin(parts, PARTS))
    y = (labels(idx, ("hand",))+labels(idx, LOWER))[ids]
    hand = parts[ids] == "hand"
    groups = components(rows, idx)[ids]
    with np.load(prior/"draws.npz", allow_pickle=False) as f:
        draws = dict(f)
    require(np.array_equal(draws["ids"], ids) and np.array_equal(draws["fold"], folds[ids]), "cohort")
    out.mkdir()
    results = {}
    for key, model in MODELS.items():
        archive = check_archive(source/model, model, load(source/"plan/seal.json")["files"]["public.jsonl"])
        x, _, text = input_views(archive, rows)
        with np.load(prior/(key+".npz"), allow_pickle=False) as f:
            a, b = compare(x[ids], np.repeat(text[ids, None], 2, axis=1), hand, y, folds[ids], draws, dict(f))
        np.savez(out/(key+".npz"), image=a, text=b)
        results[key] = contrast(a, b, hand, y, groups)
        print(key, results[key], flush=True)
    dump(out/"single.json", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("source", "prior", "out"):
        parser.add_argument(arg, type=Path)
    run(**vars(parser.parse_args()))
