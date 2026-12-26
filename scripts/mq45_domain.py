"""Compare supervision sources on frozen MirrorQA training feature archives.

python -B scripts/mq45_domain.py MQ16 MQ30_FIT NEW
Writes private samples, held-out scores and a seal before computing aggregates.
"""
import argparse
from pathlib import Path
import numpy as np

from mq8_data import digest, dump
from mq16_fit import check_archive, direct, load, require
from mq23_transfer import verify
from mq25_data import MQ16, MODELS, SEED
from mq25_fit import FOLDS, input_views
from mq25_score import sign
from mq30_data import PARTS, LOWER, components, labels, plan
from mq30_stats import match, rank
from mq34_joint import frozen, FIT
from mq34_stats import effect
from mq41_score import bootstrap

REPEATS = 16
POOLS = ("hand", "lower")


def sample(fold, is_hand, y, k):
    """Determine the common quota solely from the three eligible folds."""
    buckets = {}
    for name, mask in zip(POOLS, (is_hand, ~is_hand)):
        eligible = np.flatnonzero(mask & (fold != k))
        require(np.isin(y[eligible], [-1, 1]).all(), "training label")
        buckets[name] = [eligible[y[eligible] == s] for s in (-1, 1)]
    count = min(len(b) for pair in buckets.values() for b in pair)
    require(count > 0, "empty class")
    rng = np.random.default_rng([SEED, k, 45])
    out = {}
    for name, pair in buckets.items():
        out[name] = np.stack([np.sort(np.concatenate([
            rng.choice(b, count, replace=False) for b in pair])) for _ in range(REPEATS)])
    return out


def kernel_scores(gram, train, test, values):
    """MQ25 affine in dual form. Two rows per question, centering on train only."""
    n = len(train)
    require(len(values) == n and n > 1 and len(set(train)) == n and
            not np.intersect1d(train, test).size, "invalid split")
    def views(ids):
        return (2*ids[:, None]+np.arange(2)).ravel()
    a, b = views(train), views(test)
    g = gram[np.ix_(a, a)]
    avg = g.mean(0)
    g -= avg[None, :]+avg[:, None]-avg.mean()
    reg = 2*g.reshape(n, 2, n, 2).mean((1, 3)).trace()/n
    require(reg > 0 and np.isfinite(reg), "feature scale")
    g.flat[::2*n+1] += reg
    bias = values.mean()
    w = np.linalg.solve(g, np.repeat(values-bias, 2))
    q = gram[np.ix_(b, a)]
    q -= q.mean(1, keepdims=True)+avg[None, :]-avg.mean()
    return (q @ w + bias).reshape(-1, 2)


def evaluate(x, text, folds, hand, y, schedule, reference):
    result = {}
    for prefix, features in (("", x), ("text_", np.repeat(text[:, None], 2, axis=1))):
        z = features.reshape(len(y)*2, -1)
        gram = z @ z.T
        for name, source in zip(POOLS, (hand, ~hand)):
            matched = np.full((len(y), REPEATS), np.nan)
            full = np.full((len(y), 2), np.nan)
            for k in FOLDS:
                test = np.flatnonzero(folds == k)
                pool = np.flatnonzero(source & (folds != k))
                full[test] = kernel_scores(gram, pool, test, y[pool])
                for r, train in enumerate(schedule[k][name]):
                    require(np.isin(train, pool).all() and y[train].sum() == 0, "bad sample")
                    matched[test, r] = kernel_scores(gram, train, test, y[train]).mean(1)
            if name == "hand" and not prefix:
                np.testing.assert_allclose(full, reference, atol=1e-9, rtol=0)
            result[prefix+name] = matched
            result[prefix+"full_"+name] = full.mean(1, keepdims=True)
    require(all(np.isfinite(m).all() for m in result.values()), "nonfinite")
    return result


def describe(scores, y, pairs, all_pairs):
    hits = sign(scores) == y[:, None]
    total = hits.sum(0)
    require(len(pairs) and len(all_pairs), "no matched questions")
    info = dict(correct=float(total.mean()), span=[int(total.min()), int(total.max())],
                balanced=float((hits[y < 0].mean()+hits[y > 0].mean())/2),
                ties=int(np.sum(sign(scores) == 0)),
                fixed_both=float(hits[pairs].all(1).sum(0).mean()),
                fixed_rank=float(rank(scores, pairs).mean()),
                prompt_rank=float(np.mean([rank(scores, p).mean() for p in all_pairs])))
    return info, hits.mean(1)


def summary(scores, questions, sources, parts, groups, y):
    out = {}
    for p in (*PARTS, "lower"):
        mask = np.isin(parts, LOWER) if p == "lower" else parts == p
        pairs, all_pairs = match(questions[mask], y[mask], sources[mask])
        w = bootstrap(groups[mask])
        methods, hits = {}, {}
        for key, z in scores.items():
            methods[key], hits[key] = describe(z[mask], y[mask], pairs, all_pairs)
            if key.startswith("text_"):
                require(methods[key]["prompt_rank"] == .5, "text variation")
        home, away = POOLS if p == "hand" else POOLS[::-1]
        diffs = {ref: effect(*w, hits[home], hits[ref])
                 for ref in (away, "text_"+home, "native")}
        out[p] = dict(n=int(mask.sum()), clusters=len(set(groups[mask])),
                      pairs=len(pairs), prompts=len(all_pairs), methods=methods,
                      in_domain=home, versus=diffs)
    return out


def passed(model):
    lower = model["lower"]
    return (all(lower["versus"][k]["ci"][0] > 0 for k in ("hand", "text_lower"))
            and all(model[p]["versus"]["hand"]["points"] > 0 for p in LOWER)
            and lower["methods"]["lower"]["prompt_rank"] > .5)


def run(source, fit, out):
    require(__debug__, "checks required")
    rows, idx, folds, part = plan(source)
    ids = np.flatnonzero(np.isin(part, PARTS))
    groups = components(rows, idx)[ids]
    fold, parts = folds[ids], part[ids]
    require(len(ids) == 693 and all(len(set(fold[groups == c])) == 1 for c in set(groups)),
            "source overlap")
    hand = parts == "hand"
    y = (labels(idx, ("hand",))+labels(idx, LOWER))[ids]
    schedule = {k: sample(fold, hand, y, k) for k in FOLDS}
    counts = [len(schedule[k]["hand"][0]) for k in FOLDS]
    out.mkdir()
    np.savez(out/"draws.npz", ids=ids, fold=fold,
             **{f"{k}_{t}": v for k, d in schedule.items() for t, v in d.items()})
    for key, model in MODELS.items():
        ref, _ = frozen(fit, key)
        require(np.array_equal(ids, ref["index"]), "historical cohort")
        archive = check_archive(source/model, model, load(source/"plan/seal.json")["files"]["public.jsonl"])
        x, _, text = input_views(archive, rows)
        predicted = evaluate(x[ids], text[ids], fold, hand, y, schedule, ref["H"])
        predicted["native"] = direct(archive[1])["ensemble"][ids, None]
        np.savez(out/(key+".npz"), **predicted)
        print(key, "H matches, matched per fold", counts, flush=True)
    files = {f.name: digest(f) for f in out.glob("*.npz")}
    dump(out/"seal.json", dict(files=files, mq16=MQ16, mq30=FIT, code=digest(Path(__file__)),
                               models=MODELS, repeats=REPEATS, seed=SEED))
    verify(out, load(out/"seal.json")["files"])
    results = {}
    for key in MODELS:
        with np.load(out/(key+".npz"), allow_pickle=False) as scores:
            results[key] = summary(dict(scores), np.array([rows[i]["question"] for i in ids]),
                                   np.array([idx[i]["group"] for i in ids]), parts, groups, y)
    dump(out/"summary.json", dict(results=results, per_fold=counts, seed=SEED, repeats=REPEATS,
                                  supported=all(passed(r) for r in results.values())))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("source", "fit", "out"):
        parser.add_argument(arg, type=Path)
    run(**vars(parser.parse_args()))
