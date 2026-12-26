"""MQ37 training replay, no new model or detector, from repository root.

mq37_run.py MQ16 MQ8 MQ28 MQ30_FIT MQ34_RUN MQ35_RUN MQ36_RUN NEW
Seal both models and pose subsets, then compare fixed decisions and assistance.
"""
import argparse
from pathlib import Path
import numpy as np

from mq8_data import digest, dump, DATA
from mq16_fit import require, load
from mq20_evidence import ANN
from mq23_transfer import verify
from mq25_score import sign
from mq30_data import plan, components, decode, prior
from mq34_joint import frozen, MODELS, FIT
from mq35_run import rebuild
from mq36_run import verify_old, OLD
from mq37_pool import analysis, policy, overlap, strata, MAIN
from mq37_source import positions, evidence

PIN = "75d9677c5258d481d771305e488d41527f9416adab24df85ece34bba58fb0b59"
HERE = Path(__file__).resolve().parent


def check(ref, old, last):
    verify_old(ref, old)
    verify(last, {"seal.json": PIN})
    verify(last, load(last/"seal.json")["files"])
    meta = load(last/"decisions.json")
    verify(last, meta["files"])
    verify(HERE, meta["code"])
    require(meta["mq35"] == OLD and meta["mq30"] == FIT, "baseline version")


def build(key, archive, prev, fit, ref, last, public, idx, folds):
    base = rebuild(key, archive, prev, fit, ref, public, idx, folds)
    with np.load(last/(key+".npz"), allow_pickle=False) as z:
        require(all(np.array_equal(base[k], z[k]) for k in ("index", "h", *MAIN)), "reference")
    ids, high, _, h = prior(prev, key, idx)
    data, _ = frozen(fit, key)
    with np.load(fit/(key+".npz"), allow_pickle=False) as f:
        low, word = (f[k][data["marked"]] for k in ("native", "word"))
    require(np.array_equal(base["index"], ids) and np.array_equal(base["h"], h)
            and low.shape == high.shape == (240, 2) and word.shape == (240,)
            and all(np.isfinite(x).all() for x in (high, low, word)), "direct inputs")
    state, xy = positions(archive, idx, ids, h)
    return dict(index=ids, h=h, state=state, single=policy(base["M"], state),
                low=sign(low.mean(1)), high=sign(high.mean(1)), word=sign(word),
                **{k: base[k] for k in MAIN}), xy


def answers(ids, idx):
    path = DATA/"train_gold.jsonl"
    require(digest(path) == load(DATA/"manifest.json")["outputs"][path.name], "answer manifest")
    keys = [idx[i]["id"] for i in ids]
    with path.open("rb") as f:
        allowed = decode(f, set(keys))
    return np.array([allowed[k] for k in keys])


def run(base, archive, prev, fit, ref, old, last, out):
    require(__debug__, "assertions required")
    check(ref, old, last)
    public, idx, folds, parts = plan(base)
    shared, files = None, {}
    out.mkdir()
    for key in MODELS:
        d, xy = build(key, archive, prev, fit, ref, last, public, idx, folds)
        ids, h, state = d["index"], d["h"], d["state"]
        if shared is None:
            shared = ids, h, state
        require(all(np.array_equal(x, y) for x, y in zip(shared, (ids, h, state)))
                and len(set(ids)) == len(ids) == 240 and (parts[ids] == "hand").all(), "misalignment")
        p = out/(key+".npz")
        np.savez(p, **d)
        files[p.name] = digest(p)
    inputs = [DATA/"annotations.jsonl", ANN/"expansion_v1/selection.jsonl",
              ANN/"assisted_pilot_v1/review_packet.jsonl", ANN/"assisted_reviewed_v2/pairs.jsonl",
              ANN/"assisted_reviewed_v3/accepted_reviews.jsonl", Path("data/pilot_v1/selection.jsonl")]
    dump(out/"decisions.json", dict(files=files, reference=PIN, pose=digest(archive/"pose.seal.json"),
         sources={str(p): digest(p) for p in inputs}, code={p.name: digest(p) for p in HERE.glob("mq37*.py")},
         protocol=digest(HERE.parent/"reports/mq37_overlap/protocol.md")))
    verify(out, load(out/"decisions.json")["files"])
    gold = answers(ids, idx)
    groups = components(public, idx)[ids]
    require(len(set(groups)) == 199, "cluster count")
    masks = strata(h, state)
    models, failures = {}, {}
    for key in MODELS:
        with np.load(out/(key+".npz"), allow_pickle=False) as f:
            models[key], failures[key] = analysis(dict(f), gold, groups)
        r = models[key]["stats"]["all"]
        baseline = load(last/"summary.json")["models"][key]["methods"]["M"]
        require(r["M_hits"] == 4*baseline["mean"] and r["M_all"] == baseline["all"]
                and r["M_always_wrong"] == baseline["stable_wrong"], "reference score")
        print(key, "joint", r["joint"], "all M errors", r["errors"], "single", r["single"])
    combined = overlap(masks, failures)
    provenance = evidence(public, idx, ids, gold, xy, failures, masks)
    dump(out/"summary.json", dict(seed=20261226, draws=10000, models=models,
         cross=combined, evidence=provenance, validate_single=all(r["validate_single"] for r in models.values())))
    dump(out/"seal.json", {"files": {p: digest(out/p) for p in ("summary.json", "decisions.json")}})
    print(combined["all"], provenance["both_joint"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("base", "archive", "prev", "fit", "ref", "old", "last", "out"):
        parser.add_argument(arg, type=Path)
    run(**vars(parser.parse_args()))
