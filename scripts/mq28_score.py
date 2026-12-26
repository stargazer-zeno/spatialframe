"""Score sealed MQ28 policies against the training key and publish aggregates.

Usage: python -B scripts/mq28_score.py MQ16 FIT NEW.json. The two data
populations share every reviewed question. Do not combine their results.
"""
import argparse
from pathlib import Path
import numpy as np

from mq8_data import digest, dump
from mq16_fit import require, load, verify
from mq16_score import Cluster, DRAWS
from mq23_transfer import verify as pins
from mq25_data import MQ16, MODELS, SEED
from mq28_fit import identity, BUDGET
from mq28_heads import DIRECTIONS, PAIRS, answer, basic, quotas, choose, fuse

CHECKS = (("main", "always"), ("main", "pose"), ("fixed_main", "fixed_low"),
          ("fixed_main", "fixed_pose"), ("unstable", "matched_low"))


def validate(d, params, hand, folds):
    n = len(hand)
    c = d["common"]
    h = d["h"]
    valid = h != 0
    require(np.array_equal(hand, d["index"]) and c.dtype == bool and c.shape == (n,)
            and c.sum() == 240 and h.shape == (n,) and np.isin(h, [-1, 0, 1]).all()
            and (h > 0).sum() == 26 and not (valid & ~c).any(), "alignment or availability")
    counts = np.bincount(folds[valid], minlength=4)
    require(counts.tolist() == [67, 38, 34, 45], "covered counts")
    limits = quotas(counts, BUDGET)
    for name in "SAB":
        x = d[name]
        require(x.shape == (n, 2) and np.isfinite(x).all(), "nonfinite margin")
    require(not d["A"][~c].any() and not d["B"][~valid].any(), "spurious scores")
    for k in range(4):
        sel = valid & (folds == k)
        for mode, keys in [("switch", DIRECTIONS), ("fusion", PAIRS)]:
            for key in keys:
                a, b = key
                prefix = f"fold{k}_{mode}_{key}_"
                fit = {name[len(prefix):]: v for name, v in params.items() if name.startswith(prefix)}
                if mode == "switch":
                    masks, gains = choose(d[a][sel], h[sel], fit, limits[k])
                    replay = dict(masks, **{"gain_"+p: z for p, z in gains.items()})
                else:
                    replay = {"fuse_"+p: v for p, v in fuse(d[a][sel], d[b][sel], fit).items()}
                for p, expected in replay.items():
                    z = d[key+"_"+p]
                    require(z.shape == (n,) and not z[~valid].any() and z.dtype == expected.dtype
                            and np.array_equal(z[sel], expected), "policy replay failed")


def paths(v, key, valid):
    a, b = key
    fallback = v[b if a == "B" else a]
    return np.where(valid, v[a], fallback), np.where(valid, v[b], fallback)


def diagnose(first, alt, y):
    u = basic(first)[2]
    p = answer(first)
    good, other = p == y, alt == y
    result = {}
    for name, group in (("stable", ~u), ("unstable", u)):
        result[name] = dict(n=int(group.sum()), correct=int((good & group).sum()),
                            wrong=int((~good & group & (p != 0)).sum()),
                            ties=int(((p == 0) & group).sum()),
                            gains=int((~good & other & group).sum()),
                            losses=int((good & ~other & group).sum()))
    return result


def policy(base, alt, mask, y, boot, direct=False):
    pred = np.where(mask, alt, base)
    hit = pred == y
    extra = 0 if direct else int(mask.sum())
    return hit, dict(selected=int(mask.sum()), inputs=2*(len(y)+extra),
                     correct=int(hit.sum()), ties=int((pred == 0).sum()),
                     flip_correct=int((np.where(mask, -base, base) == y).sum()),
                     **boot.diff(hit, base == y))


def review(d, v, key, sel, y, folds, boot):
    h, y, folds = d["h"][sel], y[sel], folds[sel]
    valid = h != 0
    first, alt = paths({k: x[sel] for k, x in v.items()}, key, valid)
    masks = {k[len(key)+1:]: z[sel] for k, z in d.items()
             if k.startswith(key+"_") and z.dtype == bool}
    masks.update(never=np.zeros(len(y), bool), always=valid)
    outcomes, scores = {}, {}
    for name, mask in masks.items():
        require(not (mask & ~valid).any(), "invalid review")
        hit, arm = policy(first, alt, mask, y, boot, name == "always")
        scores[name], outcomes[name] = arm, hit
    if key == "SB":
        outcomes["trigger"], scores["trigger"] = policy(
            first, d["SB_fuse_extended"][sel], masks["main"], y, boot)
    pairs = {a+"_vs_"+b: boot.diff(outcomes[a], outcomes[b]) for a, b in CHECKS}
    expected = 0.
    diff = (alt == y).astype(int)-(first == y)
    for k in range(4):
        use = valid & (folds == k)
        expected += float(diff[use].mean())*int(masks["fixed_low"][use].sum())
    diag = {name: diagnose(d[key[0]][sel][sub], alt[sub], y[sub])
            for name, sub in (("all", valid), ("rare", h > 0), ("usual", h < 0))}
    return dict(arms=scores, vs=pairs, diagnostic=diag, expected_random_net=expected)


def joint(d, v, sel, y, boot):
    valid = d["h"][sel] != 0
    y = y[sel]
    arms, hits = {}, {}
    for key in PAIRS:
        raw = v[key[0]][sel]
        for mode in ("plain", "extended"):
            name = key+"_"+mode
            alt = d[key+"_fuse_"+mode][sel]
            hits[name], arms[name] = policy(raw, alt, valid, y, boot)
    versus = {name: boot.diff(hits["SB_extended"], hits[name])
              for name in ("SB_plain", "SA_extended")}
    versus["S"] = boot.diff(hits["SB_extended"], v["S"][sel] == y)
    return dict(arms=arms, vs=versus)


def evaluate(d, y, q, folds):
    v = {k: answer(d[k]) for k in "SAB"}
    common = d["common"]
    boot = Cluster(q[common])
    by_key = {k: review(d, v, k, common, y, folds, boot) for k in DIRECTIONS}
    full = review(d, v, "SB", np.ones(len(y), bool), y, folds, Cluster(q))
    fused = joint(d, v, common, y, boot)
    r = by_key["SB"]
    ok = (r["arms"]["main"]["delta_pp"] > 0 and r["vs"]["main_vs_always"]["delta_pp"] > 0
          and all(r["vs"]["fixed_main_vs_fixed_"+k]["ci_pp"][0] > 0 for k in ("low", "pose")))
    return dict(common=by_key, full_SB=full, fusion=fused,
                pass_review=ok, pass_fusion=all(x["ci_pp"][0] > 0 for x in fused["vs"].values()))


def run(source, fit, out):
    require(__debug__, "assertions required")
    pins(source, MQ16)
    seal = load(fit/"seal.json")
    require(seal["sources"] == identity() and seal["budget"] == BUDGET and seal["models"] == MODELS
            and set(seal["files"]) == {m+s for m in MODELS for s in (".npz", "_params.npz")}, "fit")
    pins(fit, seal["files"])
    rows, idx, labels, split, _, _ = verify(source)
    hand = np.flatnonzero([r["part"] == "hand" for r in idx])
    folds = split[hand]
    q = np.array([rows[i]["question"] for i in hand])
    y = labels[hand]
    results, cohort = {}, None
    for key in MODELS:
        with np.load(fit/(key+".npz"), allow_pickle=False) as data:
            d = dict(data)
        with np.load(fit/(key+"_params.npz"), allow_pickle=False) as data:
            validate(d, dict(data), hand, folds)
        flags = np.column_stack([d["common"], d["h"]])
        require(cohort is None or np.array_equal(cohort, flags), "mixed cohorts")
        cohort = flags
        results[key] = evaluate(d, y, q, folds)
        print(key, {k: v["correct"] for k, v in results[key]["common"]["SB"]["arms"].items()})
    groups = {"full": np.ones(len(y), bool), "common": d["common"], "available": d["h"] != 0}
    support = {name: dict(n=int(g.sum()), prompts=len(set(q[g])),
                          folds=np.bincount(folds[g]).tolist()) for name, g in groups.items()}
    dump(out, dict(support=support, models=results, backbones=MODELS, seed=SEED, draws=DRAWS,
                   quotas=quotas(support["available"]["folds"], BUDGET).tolist(),
                   review=all(r["pass_review"] for r in results.values()),
                   fusion=all(r["pass_fusion"] for r in results.values()),
                   protocol=seal["sources"]["protocol"],
                   scripts={p: digest(Path(__file__).with_name(p+".py"))
                            for p in ("mq28_heads", "mq28_fit", "mq28_score", "mq16_score")}))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "fit", "out"):
        cli.add_argument(name, type=Path)
    run(**vars(cli.parse_args()))
