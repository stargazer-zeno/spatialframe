"""Score the sealed MQ54 intervention using fixed held-out BBh coefficients.

python -B scripts/mq54_score.py BASE ARCHIVE GRID INPUT BLIND OLD S4 T4 S8 T8 NEW
Use MQ49 blind and MQ50 final folders, and the four outer MQ54 run directories.
Private prediction archives and aggregate result and resource summaries are separate.
"""
import argparse
import json
from pathlib import Path
import numpy as np

from mq8_data import digest, dump
from mq16_fit import load, require
from mq25_score import sign
from mq30_data import plan, labels, LOWER
from mq41_score import bootstrap
from mq53_fit import align, baseline, WIDTH
from mq54_capture import jobs, settings, replay, source

READOUTS = ("B", "H", "E", "raw", "pose", "centered")
COUNTS = {"B": 3, "H": 3, "E": 2, "raw": 3, "pose": 1, "centered": 2}


def margins(scores):
    """Positive is right for option order and second screen position for colors."""
    n = len(scores)
    require(n > 0 and scores.shape == (n, 4, 4, 10) and np.isfinite(scores).all(), "capture shape")
    letters = scores[..., 1]-scores[..., 0]
    direct = (letters[:, :3, 0]-letters[:, :3, 1])/2
    repeat = (letters[:, 3, ::2]-letters[:, 3, 1::2])/2
    colors = scores[:, :3, 2:]
    action = (np.logaddexp(colors[..., 8], colors[..., 9]) -
              np.logaddexp(colors[..., 6], colors[..., 7]))*np.array([1., -1.])
    return direct, repeat, action


def predict(scores, h, coef, fallback):
    """Calculate each arm independently. Every unavailable row keeps old H."""
    n = len(h)
    use = h != 0
    require(fallback.shape == h.shape == (n,) and coef.shape == (n, 4) and np.isfinite(coef).all()
            and np.isin(h, [-1, 0, 1]).all() and np.isin(fallback, [-1, 0, 1]).all()
            and use.sum() == len(scores), "order or coefficients")
    direct, repeat, action = margins(scores)
    z = h[use, None]
    c = coef[use]
    offset = z*c[:, 2:3]+c[:, 3:4]
    evidence = (action*c[:, None, :2]).sum(-1)*z
    status = dict(B=evidence+offset, H=direct, E=repeat, raw=action.mean(-1)*z, pose=offset,
                  centered=evidence[:, :2]-evidence[:, 2:]+offset)
    out = {}
    for name, values in status.items():
        arr = np.repeat(fallback[:, None], COUNTS[name], axis=1)
        require(values.shape == arr[use].shape and np.isfinite(values).all(), "score shape")
        arr[use] = sign(values)
        out[name] = arr.astype(np.int8)
    return out


def limits(matrix, groups):
    weights, code = bootstrap(groups)
    n = weights.shape[1]
    if n == 1:
        return 1, [None]*matrix.shape[1]
    sums = np.zeros((n, matrix.shape[1]))
    np.add.at(sums, code, matrix)
    w = weights.astype(float)
    draws = (w @ sums)/(w @ np.bincount(code))[:, None]
    return n, (100*np.quantile(draws, [.025, .975], axis=0).T).tolist()


def intervals(delta, group, linked):
    matrix = np.column_stack(list(delta.values()))
    n, ci = limits(matrix, linked)
    m, other = limits(matrix, group)
    return {k: dict(pp=100*float(a.mean()), ci=ci[i], linked=n,
                    original_ci=other[i], original=m, positive=int((a > 0).sum()),
                    negative=int((a < 0).sum())) for i, (k, a) in enumerate(delta.items())}


def section(pred, truth, group, linked, mask):
    require(mask.dtype == bool and mask.any() and truth.shape == group.shape == linked.shape
            == mask.shape, "empty or unaligned subset")
    hit = {k: (v[mask] == truth[mask, None]).astype(float) for k, v in pred.items()}
    correct = {k: a.sum(0).astype(int).tolist() for k, a in hit.items()}
    ties = {k: (v[mask] == 0).sum(0).tolist() for k, v in pred.items()}
    flips = {k: (v[mask, 1:] != v[mask, :1]).sum(0).tolist() for k, v in pred.items()}
    delta = {k: a[:, 0]-a[:, 1] for k, a in hit.items() if a.shape[1] >= 2}
    for key in ("H", "E"):
        delta["interaction_"+key] = delta["B"]-delta[key]
        delta["over_"+key] = hit["B"][:, 0]-hit[key][:, 0]
    for key in ("B", "H", "raw"):
        delta["remove_"+key] = hit[key][:, 0]-hit[key][:, 2]
    for key in ("raw", "pose", "centered"):
        delta["over_"+key] = hit["B"][:, 0]-hit[key][:, 0]
    estimates = intervals(delta, group[mask], linked[mask])
    return dict(n=int(mask.sum()), correct=correct, ties=ties, changed=flips, effects=estimates)


def gate(sections):
    counts = sections["all"]["correct"]
    tasks = ("B", "interaction_H", "interaction_E")
    def positive(k):
        ci = sections["all"]["effects"][k]["ci"]
        return bool(ci and ci[0] > 0 and sections["exact"]["effects"][k]["pp"] > 0)
    return (counts["B"][0] > max(counts["H"][0], counts["E"][0], counts["B"][2])
            and all(positive(k) for k in tasks))


def capture(base, archive, grid, inputs, key, pilot, full):
    cfg = settings(archive, key)
    reqs = [jobs(base, grid, inputs, key, mode) for mode in ("smoke", "train")]
    arrays, costs, seals = [], {}, []
    for path, mode, req in zip((pilot, full), ("smoke", "train"), reqs):
        require((path/"exit").read_text().strip() == "0", "not complete")
        folder = path/"run"
        raw = replay(folder, req, key, mode, cfg, pilot/"run" if mode == "train" else None)
        arrays.append(raw)
        seals.append(digest(folder/"seal.json"))
        with (folder/"scores.jsonl").open() as f:
            rows = [json.loads(line) for line in f]
        meta = load(folder/"seal.json")
        tokens = np.asarray([r["tokens"] for r in rows])
        costs[mode] = dict(images=len(req), inputs=int(tokens.size),
            tokens=tokens.sum((0, 2)).tolist(), seconds=meta["seconds"],
            peak_mib=meta["peak_mib"], min_free_mib=min(r["free"] for r in rows),
            forward=sum(r["forward"] for r in rows), pause=sum(r["pause"] for r in rows))
    bank = {job[0]: n for n, job in enumerate(reqs[1])}
    subset = [bank[item[0]] for item in reqs[0]]
    require([reqs[1][n][3] for n in subset] == [item[3] for item in reqs[0]], "pilot alignment")
    delta = abs(arrays[0]-arrays[1][subset])
    costs["repeat"] = dict(maximum=float(delta.max()), mean=float(delta.mean()),
                           different=int(np.count_nonzero(delta)), size=int(delta.size))
    return np.array(list(bank)), arrays[1], costs, seals


def run(base, archive, grid, inputs, blind, old, s4, t4, s8, t8, out):
    config = source() | {"analysis": digest(Path(__file__))}
    data = {key: capture(base, archive, grid, inputs, key, *paths)
            for key, paths in zip(WIDTH, ((s4, t4), (s8, t8)))}
    meta = plan(base)
    truth = labels(meta[1], ("hand",))+labels(meta[1], LOWER)
    out.mkdir()
    result, costs, seals = {}, {}, {}
    for key, (sequence, scores, cost, stamp) in data.items():
        costs[key], seals[key] = cost, stamp
        rows, ids, use, group, linked, _ = align(inputs, key, meta)
        require(np.array_equal(ids[use], sequence), "sequence")
        folds = meta[2][ids]
        h, H, bbh = baseline(key, blind, old, ids, folds, use)
        betas = load(old/("joint_"+key+".json"))
        coef = np.asarray([betas[f]["bbh"] for f in folds])
        pred = predict(scores, h, coef, H)
        exact = use & np.array([r["match"] == "exact" for r in rows])
        masks = dict(all=np.ones_like(use), available=use, exact=exact)
        for part in ("hand", "foot", "leg"):
            masks[part] = meta[3][ids] == part
        y = truth[ids]
        details = {k: section(pred, y, group, linked, m) for k, m in masks.items()}
        history = {k: dict(correct=int((a == y).sum()), changed=int((a != pred[k][:, 0]).sum()))
                   for k, a in (("H", H), ("B", bbh))}
        count = {k: sum(r["match"] == k and bool(r["uv"]) for r in rows)
                 for k in ("exact", "padded", "missing")}
        result[key] = dict(history=history, matches=count, subsets=details, passed=gate(details))
        np.savez(out/(key+".npz"), ids=ids, h=h, **pred)
        print(key, result[key]["passed"], details["all"]["correct"], history, flush=True)
    require(config == source() | {"analysis": digest(Path(__file__))}, "code changed")
    dump(out/"results.json", dict(models=result, passed=all(v["passed"] for v in result.values())))
    dump(out/"cost.json", costs)
    dump(out/"seal.json", dict(config=config, captures=seals,
                               files={p.name: digest(p) for p in out.iterdir()}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("base", "archive", "grid", "inputs", "blind", "old", "s4", "t4", "s8", "t8", "out"):
        parser.add_argument(arg, type=Path)
    run(**vars(parser.parse_args()))
