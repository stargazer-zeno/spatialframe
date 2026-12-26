"""Evaluate sealed MQ53 predictions. No model or threshold selection.

python -B scripts/mq53_score.py BASE INPUT FIT NEW
Only aggregated metrics are written. All contrasts are response minus control.
"""
import argparse
from pathlib import Path
import numpy as np

from mq8_data import dump, digest
from mq16_fit import load, require
from mq23_transfer import verify
from mq30_data import labels, plan, LOWER
from mq41_score import bootstrap
from mq46_pairs import pairs
from mq53_fit import ARMS, FITTED, INPUT, WIDTH, align, source

METHODS = (*ARMS, "H", "BBh")


def rates(hit, group):
    """Whole-component resampling with a common draw matrix for every control."""
    x = np.column_stack([hit[k] for k in METHODS]).astype(float)
    require(len(x) > 0 and len(group) == len(x) and np.isfinite(x).all() and
            (x >= 0).all() and (x <= 1).all(), "rate table")
    w, ids = bootstrap(group)
    delta = x[:, :1]-x[:, 1:]
    net = np.zeros((w.shape[1], len(METHODS)-1))
    np.add.at(net, ids, delta)
    draws = w.astype(float)
    gaps = draws @ net / (draws @ np.bincount(ids))[:, None]
    limits = np.quantile(100*gaps, [.025, .975], axis=0).T
    by = {k: dict(pp=float(100*delta[:, j].mean()),
                  ci=limits[j].tolist() if len(net) > 1 else None)
          for j, k in enumerate(METHODS[1:])}
    return dict(n=len(x), components=len(net), rates={k: float(x[:, j].mean())
                for j, k in enumerate(METHODS)}, gaps=by)


def pair_report(edges, hit, groups):
    if not len(edges):
        return dict(pairs=0)
    i, j, q = edges.T
    _, first, inv = np.unique(q, return_index=True, return_inverse=True)
    require(np.array_equal(groups[i], groups[j]) and
            np.array_equal(groups[i], groups[i[first]][inv]), "group split")
    macro = {k: np.bincount(inv, weights=a[i] & a[j])/np.bincount(inv) for k, a in hit.items()}
    return dict(pairs=len(q), **rates(macro, groups[i[first]]))


def region(pred, y, groups):
    hit = {k: pred[k] == y for k in METHODS}
    result = rates(hit, groups)
    result["correct"] = {k: int(v.sum()) for k, v in hit.items()}
    result["ties"] = {k: int((v == 0).sum()) for k, v in pred.items()}
    for k, entry in result["gaps"].items():
        entry.update(gained=int((hit["response"] & ~hit[k]).sum()),
                     hurt=int((hit[k] & ~hit["response"]).sum()))
    return result


def passed(all_rows):
    gain = all_rows["gaps"]
    ci = gain["wrong"]["ci"]
    return bool(gain["BBh"]["pp"] > 0 and ci is not None and ci[0] > 0)


def validate(fit):
    seal = load(fit/"seal.json")
    require(seal.get("training") is True and seal["source"] == source()
            and seal["input"] == INPUT and seal["historical"] == FITTED
            and set(seal["captures"]) == set(WIDTH) and
            all(len(v) == 2 and all(len(s) == 64 for s in v) for v in seal["captures"].values())
            and set(seal["files"]) == {"audit.json", "q4.npz", "q8.npz",
                                       "q4_heads.json", "q8_heads.json"}, "fit provenance")
    verify(fit, seal["files"])


def run(base, inputs, fit, out):
    validate(fit)
    meta = plan(base)
    out.mkdir()
    truth = labels(meta[1], ("hand",))+labels(meta[1], LOWER)
    result = {}
    for key in WIDTH:
        rows, ids, use, group, linked, _ = align(inputs, key, meta)
        with np.load(fit/(key+".npz"), allow_pickle=False) as f:
            require(set(f.files) == {"ids", "h", *METHODS} and np.array_equal(f["ids"], ids)
                    and np.array_equal(f["h"] != 0, use), "feature alignment")
            pred = {k: f[k] for k in METHODS}
        require(all(a.shape == ids.shape and np.isin(a, [-1, 0, 1]).all() and
                    np.array_equal(a[~use], pred["H"][~use]) for a in pred.values()), "fallback")
        part, y = meta[3][ids], truth[ids]
        masks = {"all": np.ones(len(ids), bool), "available": use, "fallback": ~use,
                 "exact": np.array([r["match"] == "exact" for r in rows]) & use,
                 "lower": np.isin(part, LOWER)}
        masks.update({k: part == k for k in ("hand", *LOWER)})
        details = {name: region({k: v[m] for k, v in pred.items()}, y[m], group[m])
                   for name, m in masks.items()}
        hit = {k: a == y for k, a in pred.items()}
        links = pairs([meta[0][j] for j in ids], [meta[1][j] for j in ids], y)
        paired = {k: pair_report(links[k], hit, group) for k in ("change", "keep")}
        extra = rates(hit, linked)
        result[key] = dict(passed=passed(details["all"]), subsets=details, pairs=paired,
                           wrong_linked=dict(groups=extra["components"], **extra["gaps"]["wrong"]))
        print(key, result[key]["passed"], details["all"]["correct"], flush=True)
    dump(out/"results.json", dict(models=result, passed=all(v["passed"] for v in result.values())))
    dump(out/"seal.json", dict(fit=digest(fit/"seal.json"), score=digest(Path(__file__)),
                               files={"results.json": digest(out/"results.json")}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "inputs", "fit", "out"):
        parser.add_argument(name, type=Path)
    run(**vars(parser.parse_args()))
