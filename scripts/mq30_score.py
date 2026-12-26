"""Score sealed hand-only transfer on MirrorQA training questions.

Usage: python -B scripts/mq30_score.py MQ16 MQ28 INVENTORY.json FIT NEW.json.
Targets only enter evaluation. The historical assisted boxes are audited
separately from the models and cannot affect inclusion or prediction.
"""
import argparse
from pathlib import Path
import numpy as np

from mq8_data import digest, dump
from mq16_fit import load, require, check_archive
from mq16_score import DRAWS as BOOT
from mq20_evidence import inventory
from mq23_transfer import verify
from mq25_data import MODELS, SEED
from mq25_fit import input_views
from mq25_heads import apply
from mq25_score import sign
from mq30_data import plan, components, labels, PARTS, LOWER
from mq30_fit import mapping, identity, transfer, FUSIONS, BASIC, DRAWS
from mq30_stats import score, match

ASSISTED = {
    "pilot_v1/selection.jsonl": "f215dcac73a8de6f436e565b3372ae69caa005923a61f48c07ba13933eb5f794",
    "annotations/assisted_pilot_v1/review_packet.jsonl": "c90e17a67a305d6a924030fa47f0dc099455e85f4106d4532949f3130b812ded",
    "annotations/assisted_reviewed_v2/pairs.jsonl": "bf966285bf12fe1152788682b58f4edf9f11308584a100efbcd2b49db30bac41",
    "annotations/expansion_v1/selection.jsonl": "79d199df8a1da9349ad23af343f110b5aa1fb3d5a95d29c2a989cd7999b58c88",
    "annotations/assisted_reviewed_v3/accepted_reviews.jsonl": "357ffdadda499bd7b11d56eede154f92cf754722280f1a4350f8e13918917b74",
}


def assisted(rows, idx, parts, y):
    verify(Path("data"), ASSISTED)
    lookup = {"mq_"+r["sha"][:20]: i for i, r in enumerate(rows) if parts[i] in LOWER}
    require(len(lookup) == 369, "ambiguous lookup")
    new = inventory(lookup, rows, False)
    old = inventory(lookup, rows, True)
    require(not set(old) & set(new), "duplicate reference")
    lookup = {**new, **old}
    out = {}
    for p in LOWER:
        ix = np.flatnonzero(parts == p)
        flags = np.array([i in lookup for i in ix])
        pairs, _ = match([rows[i]["question"] for i in ix], y[ix], [idx[i]["group"] for i in ix])
        out[p] = dict(n=int(flags.sum()), independently_verified=0,
                      conflicts=sum(int((lookup[i][1] == "right") != (y[i] > 0)) for i in ix if i in lookup),
                      matched=np.bincount(flags[pairs].sum(1), minlength=3).tolist())
    return out


def check(d, params, marked, x, text, part, f):
    loc, a, u, h = marked
    g = f[loc]
    require(np.array_equal(loc, d["marked"]) and d["null"].shape == (len(f), 2, DRAWS)
            and all(np.isfinite(z).all() for z in [*d.values(), *params.values()]), "outputs")
    np.testing.assert_allclose(d["H"], d["P"]+d["residual"], atol=1e-10, rtol=0)
    for k in range(4):
        sel, val = f == k, g == k
        expected = [int(((part == "hand") & ~sel).sum()), int((~val & (h != 0)).sum()),
                    int(sel.sum()), int(val.sum())]
        require(d["sizes"][k].tolist() == expected, "train sizes")
        coef = params[f"fold{k}_linear"]
        pred = apply(x[sel], coef)
        for j, key in enumerate(("H", "P", "residual")):
            np.testing.assert_allclose(d[key][sel], pred[:, :, j], atol=1e-10, rtol=0)
        np.testing.assert_allclose(d["text"][sel], apply(text[sel], coef[:, :1])[:, 0], atol=1e-10, rtol=0)
        fit = {key: params[f"fold{k}_{key}"] for key in FUSIONS}
        replay = transfer(d["H"][loc[val]], a[val], u[val], h[val], fit)
        require(all(np.array_equal(replay[key], d[key][val]) for key in FUSIONS), "fusion replay")


def source_score(d, y):
    loc = d["marked"]
    runs = {k: d[k] for k in FUSIONS}
    runs["H"] = np.repeat(sign(d["H"][loc].mean(1))[:, None], 4, axis=1)
    return {k: dict(correct=float((v == y[loc, None]).sum(0).mean()),
                    cells=(v == y[loc, None]).sum(0).tolist(), inputs=2*len(loc)) for k, v in runs.items()}


def run(source, previous, inputs, fit, out):
    require(__debug__, "assertions required")
    seal = load(fit/"seal.json")
    require(seal["sources"] == identity() and seal["models"] == MODELS
            and seal["inventory"] == digest(inputs) and
            set(seal["files"]) == {k+s for k in MODELS for s in (".npz", "_params.npz")}, "seal")
    verify(fit, seal["files"])
    rows, idx, folds, parts = plan(source)
    ix = np.flatnonzero(np.isin(parts, PARTS))
    q = np.array([rows[i]["question"] for i in ix])
    f, part = folds[ix], parts[ix]
    sources = np.array([idx[i]["group"] for i in ix])
    clusters = components(rows, idx)[ix]
    data = {}
    for key, model in MODELS.items():
        archive = check_archive(source/model, model, load(source/"plan/seal.json")["files"]["public.jsonl"])
        x, _, text = input_views(archive, rows)
        with np.load(fit/(key+".npz"), allow_pickle=False) as npz:
            d = dict(npz)
        require(np.array_equal(d["index"], ix), "output row mapping")
        with np.load(fit/(key+"_params.npz"), allow_pickle=False) as npz:
            check(d, dict(npz), mapping(previous, key, idx, ix), x[ix], text[ix], part, f)
        data[key] = d
    # Only after both archives have been verified and replayed.
    lower = labels(idx, LOWER)
    y = (lower+labels(idx, ("hand",)))[ix]
    aux = assisted(rows, idx, parts, lower)
    results = {}
    for key, d in data.items():
        stats = {}
        for name in (*PARTS, "lower"):
            sel = np.isin(part, LOWER) if name == "lower" else part == name
            z = {k: d[k][sel] for k in (*BASIC, "null")}
            stats[name] = score(z, BASIC, q[sel], y[sel], sources[sel], clusters[sel], f[sel])
        results[key] = dict(parts=stats, source_only=source_score(d, y),
                            pass_transfer=all(stats[p]["passed"] for p in LOWER))
        print(key, {p: [v["arms"][k]["correct"] for k in ("native", "H", "P", "text")]
                    for p, v in stats.items()}, results[key]["pass_transfer"])
    require(np.array_equal(data["q4"]["changed"], data["q8"]["changed"]), "null draws")
    counts = {k: dict(min=v.min(1).tolist(), mean=v.mean(1).tolist(), max=v.max(1).tolist())
              for k, v in zip(("global", "prompt"), d["changed"].transpose(1, 0, 2))}
    dump(out, dict(models=results, assisted=aux, draws=BOOT, shuffles=DRAWS, seed=SEED, backbones=MODELS,
                   changes=counts, sizes=d["sizes"].tolist(), sources=seal["sources"],
                   pass_transfer=all(v["pass_transfer"] for v in results.values()),
                   scripts={n: digest(Path(__file__).with_name("mq"+n+".py"))
                            for n in ("30_stats", "30_score", "20_evidence", "16_score")}))
    print("MirrorQA train 369 lower, native/H/P/text", out.resolve())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "previous", "inputs", "fit", "out"):
        cli.add_argument(key, type=Path)
    run(**vars(cli.parse_args()))
