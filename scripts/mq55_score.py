"""Measure paired placement effects for two complete MQ55 training captures.

python -B scripts/mq55_score.py BASE ARCHIVE GRID INPUT MAP BLIND OLD MQ54 S4 T4 S8 T8 NEW
Use outer directories for the four fresh runs. Per-row arrays stay private.
"""
import argparse
import json
from pathlib import Path
import numpy as np

from mq8_data import digest, dump
from mq16_fit import load, require
from mq23_transfer import verify
from mq25_score import sign
from mq30_data import plan, labels, LOWER
from mq53_fit import align, baseline
from mq54_score import intervals
from mq55_capture import MAP, jobs, replay, settings, source, WIDTH

HISTORY = "0daeaa91c4b361a0ac1c0e99210c81cf96faf1a68c0d7aec793cb4a0502664e0"


def predict(v, h, weights):
    """Return A,B,C,D as columns for original-Q, original-W, moved-Q, moved-W."""
    n = len(v)
    require(v.shape == (n, 2, 4, 10) and np.isfinite(v).all(), "invalid logits")
    require(h.shape == (n,) and np.isin(h, [-1, 1]).all() and weights.shape == (n, 4)
            and np.isfinite(weights).all(), "invalid map")
    margin = np.logaddexp(v[..., 8], v[..., 9])-np.logaddexp(v[..., 6], v[..., 7])
    pos = margin.reshape(n, 2, 2, 2).transpose(0, 2, 1, 3)*[1., -1.]
    direct = pos.mean(-1)
    plain = direct*h[:, None, None]
    bbh = (pos*weights[:, None, None, :2]).sum(-1)*h[:, None, None]
    bbh += (weights[:, 2]*h+weights[:, 3])[:, None, None]
    delta = (direct[:, 0, 0]-direct[:, 1, 0])*h
    return dict(B=sign(bbh.reshape(n, 4)), raw=sign(plain.reshape(n, 4)), delta=sign(delta))


def effects(u):
    a, b, c, d = u.T
    return dict(original=a-b, moved=c-d, placement=a-c, placement_W=b-d,
                interaction=(a-b)-(c-d))


def summarize(pred, y, group, linked, mask):
    require(mask.shape == y.shape == group.shape == linked.shape and mask.dtype == bool and mask.any(),
            "empty or unaligned subset")
    y = y[mask]
    hits, gaps, counts, ties, flips = {}, {}, {}, {}, {}
    for k in ("B", "raw"):
        p = pred[k][mask]
        hits[k] = (p == y[:, None]).astype(float)
        counts[k] = hits[k].sum(0).astype(int).tolist()
        ties[k] = (p == 0).sum(0).tolist()
        flips[k] = (p[:, :2] != p[:, 2:]).sum(0).tolist()
        gaps.update({k+"_"+name: v for name, v in effects(hits[k]).items()})
    method = pred["delta"][mask]
    counts["delta"] = int((method == y).sum())
    ties["delta"] = int((method == 0).sum())
    for k in hits:
        gaps["delta_vs_"+k] = (method == y)-hits[k][:, 0]
    return dict(n=len(y), correct=counts, ties=ties, moved_flips=flips,
                effects=intervals(gaps, group[mask], linked[mask]))


def gate(parts):
    core = parts["shift"]["effects"]
    def passed(key):
        ci = core[key]["ci"]
        return bool(ci and ci[0] > 0)
    return dict(mechanism=passed("B_placement") and passed("B_interaction") and
                parts["exact"]["effects"]["B_interaction"]["pp"] > 0 and
                core["raw_interaction"]["pp"] > 0,
                method=passed("delta_vs_raw") and passed("delta_vs_B"))


def capture(base, archive, grid, inputs, layout, key, pilot, full):
    cfg = settings(archive, key)
    tables, batches, seals, costs = [], [], [], {}
    for folder, mode in ((pilot, "smoke"), (full, "train")):
        require((folder/"exit").read_text().strip() == "0", "incomplete run")
        reqs = jobs(base, grid, inputs, layout, key, mode)
        r = folder/"run"
        data = replay(r, reqs, key, mode, cfg, pilot/"run" if mode == "train" else None)
        states = np.load(r/"states.npy", mmap_mode="r", allow_pickle=False)
        projection = np.load(r/"projection.npy", allow_pickle=False)
        require(states.shape == (*data.shape[:3], WIDTH[key]) and projection.shape == (10, WIDTH[key]),
                "states shape")
        err = float(abs(states.astype(float) @ projection.T-data).max())
        require(err < .005, "state projection")
        tables.append(data)
        batches.append(reqs)
        seals.append(digest(r/"seal.json"))
        meta = load(r/"seal.json")
        with (r/"scores.jsonl").open() as f:
            rows = [json.loads(line) for line in f]
        tokens = np.array([rec["tokens"] for rec in rows])
        costs[mode] = dict(images=len(reqs), inputs=int(tokens.size), forward=sum(
            rec["forward"] for rec in rows), seconds=meta["seconds"], peak_mib=meta["peak_mib"],
            tokens=int(tokens.sum()), max_error=err, free_mib=min(rec["free"] for rec in rows))
    lookup = {job[0]: i for i, job in enumerate(batches[1])}
    where = [lookup[job[0]] for job in batches[0]]
    require([batches[1][i][3] for i in where] == [job[3] for job in batches[0]], "pilot match")
    diff = abs(tables[0]-tables[1][where])
    costs["repeat"] = dict(n=int(diff.size), changed=int(np.count_nonzero(diff)), maximum=float(diff.max()))
    return np.array(list(lookup)), tables[1], costs, seals


def model(meta, truth, inputs, layout, blind, old, previous, key, seq, scores):
    rows, ids, use, group, linked, _ = align(inputs, key, meta)
    geometry = load(layout/"rows.json")
    require([r["i"] for r in geometry] == ids.tolist(), "layout id")
    dy = np.array([r["dy"] for r in geometry])
    move = dy != 0
    require(np.array_equal(ids[move], seq) and use[move].all() and int(move.sum()) == 404, "pair set")
    folds = meta[2][ids]
    h, fallback, _ = baseline(key, blind, old, ids, folds, use)
    w = load(old/("joint_"+key+".json"))
    weights = np.array([w[f]["bbh"] for f in folds])
    with np.load(previous/"score"/(key+".npz"), allow_pickle=False) as history:
        require(np.array_equal(ids, history["ids"]) and np.array_equal(h, history["h"]), "history")
        base = history["B"][:, 0]
        require(np.array_equal(fallback[~use], base[~use]), "missing candidates")
        archived = {k: history[k][move, :2] for k in ("B", "raw")}
    changed = predict(scores, h[move], weights[move])
    pred = {}
    for k, p in changed.items():
        out = base.copy() if k == "delta" else np.repeat(base[:, None], 4, axis=1)
        out[move] = p
        pred[k] = out
    y = truth[ids]
    masks = dict(shift=move, all=np.ones_like(move), up=dy < 0, down=dy > 0,
                 nominal=np.array([abs(r["ratio"]-.25) < .005 for r in geometry]),
                 exact=move & np.array([r["match"] == "exact" for r in rows]))
    for part in ("hand", "foot", "leg"):
        masks[part] = move & (meta[3][ids] == part)
    parts = {k: summarize(pred, y, group, linked, m) for k, m in masks.items()}
    drift = {}
    for k, older in archived.items():
        drift[k] = dict(changed=(older != changed[k][:, :2]).sum(0).tolist(),
                        correct=(older == y[move, None]).sum(0).tolist())
    return dict(subsets=parts, drift=drift, passed=gate(parts)), dict(ids=ids, h=h, dy=dy, **pred)


def run(base, archive, grid, inputs, layout, blind, old, previous, s4, t4, s8, t8, out):
    prior = previous/"score"
    require(digest(prior/"seal.json") == HISTORY and digest(layout/"seal.json") == MAP, "prior")
    verify(prior, load(prior/"seal.json")["files"])
    config = source() | {k: digest(Path(__file__).with_name(k)) for k in
                         ("mq55_score.py", "mq54_score.py", "mq53_fit.py", "mq41_score.py")}
    data = {key: capture(base, archive, grid, inputs, layout, key, *paths)
            for key, paths in zip(WIDTH, ((s4, t4), (s8, t8)))}
    meta = plan(base)
    truth = labels(meta[1], ("hand",))+labels(meta[1], LOWER)
    out.mkdir()
    results, costs, seals = {}, {}, {}
    for key, (seq, scores, cost, stamps) in data.items():
        res, arrays = model(meta, truth, inputs, layout, blind, old, previous, key, seq, scores)
        results[key], costs[key], seals[key] = res, cost, stamps
        np.savez(out/(key+".npz"), **arrays)
        print(key, res["passed"], res["subsets"]["shift"]["correct"], res["drift"], flush=True)
    report = {name: all(z["passed"][name] for z in results.values()) for name in ("method", "mechanism")}
    dump(out/"results.json", dict(models=results, passed=report))
    dump(out/"cost.json", costs)
    dump(out/"seal.json", dict(config=config, history=HISTORY, layout=MAP, captures=seals,
                               files={p.name: digest(p) for p in out.iterdir()}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("base", "archive", "grid", "inputs", "layout", "blind", "old", "previous",
                "s4", "t4", "s8", "t8", "out"):
        parser.add_argument(arg, type=Path)
    run(**vars(parser.parse_args()))
