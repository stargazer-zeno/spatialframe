"""Reproduce MQ16 pair errors and join MQ17 interventions with MQ8 colors.

Usage: python -B scripts/mq19_pairs.py MQ16 MQ17 MQ8 MQ10 NEW_DIRECTORY.
Writes public aggregates to pairs.json and a private hand-level trace to trace.json.
All scored inputs are from earlier sealed runs on training questions.
"""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from mq8_data import checked, digest, dump
from mq8_read import read_scores
from mq16_fit import direct, load, verify
from mq16_score import pairs
from mq17_data import check
from mq17_score import archive, join_mirror, replay, unpack
from mq17_stats import collect


def count(a):
    return int(np.count_nonzero(a))


def outcomes(scores, ix):
    """A pair can be separable in each order even if one threshold cannot serve both."""
    left, right = scores[ix[:, 0]], scores[ix[:, 1]]
    check(left.shape == right.shape == (len(ix), 2), "need two scores per question")
    check(np.isfinite(left).all() and np.isfinite(right).all(), "non-finite margin")
    steps = right > left
    ordered = steps.all(1)
    ok = ((left < 0) & (right > 0)).all(1)
    joint = right.min(1) > left.max(1)
    changed = np.sign(scores[ix, 0]) != np.sign(scores[ix, 1])
    return dict(four=ok, threshold=ordered & ~ok, joint_only=joint & ~ok,
                one_order=steps.sum(1) == 1, neither=~steps.any(1),
                tied=(left == right).any(1), order_change=changed.any(1),
                same_at_least_once=(left * right > 0).any(1),
                sign_tie=((left == 0) | (right == 0)).any(1))


def metrics(scores, ix):
    return dict(n=len(ix), **{k: count(v) for k, v in outcomes(scores, ix).items()})


def cross(a, b):
    check(a.dtype == b.dtype == bool and a.shape == b.shape, "unaligned flags")
    return dict(both=count(a & b), first=count(a & ~b), second=count(~a & b),
                neither=count(~(a | b)))


def combinations(rows, y, mask):
    """All opposite-label comparisons grouped by the exact full prompt."""
    groups = defaultdict(lambda: [[], []])
    for i in np.flatnonzero(mask):
        row = rows[i]
        groups[row['question'], tuple(row['options'])][int(y[i] > 0)].append(i)
    return [np.array([(i, j) for i in a for j in b], dtype=int)
            for a, b in groups.values() if a and b]


def sensitivity(scores, groups):
    blocks = [outcomes(scores, ix) for ix in groups]
    if not blocks:
        return None
    macro = {k: float(np.mean([r[k].mean() for r in blocks])) for k in blocks[0]}
    return dict(prompts=len(groups), combinations=sum(map(len, groups)), macro=macro)


def groups_for(parts):
    yield "all", np.ones(len(parts), dtype=bool)
    yield "limbs", ~np.isin(parts, ["ear", "eye"])
    for key in sorted(set(parts)):
        yield str(key), parts == key


def coverage(ix, full, use, total):
    present = np.zeros(total, bool)
    present[full[use]] = True
    n = present[ix].sum(axis=1)
    return dict(two=count(n == 2), one=count(n == 1), none=count(n == 0),
                images=int(n.sum()))


def mask_effect(scores, local, part, y):
    if not len(local):
        return None
    base, real, ref = collect(scores, local, part)
    label = y[local, None, None]
    base = base[:, None, :]
    drop = ((ref - real) * label).mean((1, 2))
    return dict(images=len(local), decisions=real.size, positive=count(drop > 0),
                mean=float(drop.mean()), real_changed=count(np.sign(real) != np.sign(base)),
                ref_changed=count(np.sign(ref) != np.sign(base)),
                real_hits=count(real * label > 0), ref_hits=count(ref * label > 0))


def linked(ix, flags, full, y, arm, values, colors):
    """Keep single-endpoint images and do not impute the other endpoint."""
    result = {}
    flips = (colors[:, :, 0] * colors[:, :, 1]) < 0
    for name, sel in [("all", np.ones(len(ix), bool)), ("four", flags["four"]),
                      ("miss", ~flags["four"])]:
        ids = np.flatnonzero(np.isin(full, ix[sel]))
        act, side = flips[ids].T
        result[name] = dict(images=len(ids), action=count(act), identity=count(side),
                            both=count(act & side),
                            hand=mask_effect(values, ids, 'hand', y),
                            arm=mask_effect(values, ids[arm[ids]], 'arm', y))
    return result


def run(a, d, m, o, out):
    rows, idx, y, folds, sources, _ = verify(a)
    parts = np.array([v["part"] for v in idx])
    ix = pairs(rows, y)
    check(len(ix) == 175 and len(np.unique(ix)) == 350, "pair count")
    check(np.all(y[ix] == [-1, 1]) and np.all(folds[ix[:, 0]] == folds[ix[:, 1]]),
          "pairs or folds changed")
    hand = ix[parts[ix[:, 0]] == "hand"]
    check(len(hand) == 17, "hand pair count")
    items = checked(d/'plan', 'items.jsonl', 'seal.json')
    primary = load(Path('reports/mq17_identity/primary.json'))
    check(primary['plan'] == load(d/'plan'/'seal.json'), "MQ17 changed")
    full, old, args = join_mirror(m, o, items[:184], rows, idx, y)
    labels, _, _, known, arm, separate = args
    keep = dict(hand=np.ones(len(full), bool), arm=arm, separate=separate, assisted=known >= 0)
    data = dict(coverage={k: coverage(hand, full, v, len(rows)) for k, v in keep.items()},
                prompts=len({rows[i]['question'] for i in hand[:, 0]}),
                models={}, code=digest(Path(__file__)))
    flags, traces = {}, {}
    for model, (h, z, *_) in sources.items():
        heads, scores = replay(model, a, rows, y, folds, h)
        keys, logits, state, seal = archive(d, model, items)
        check(seal == primary['models'][model]['archive'], 'archive changed')
        values, _, _ = unpack(keys, logits, state, len(items), heads, folds[full])
        loc = m / ('q8' if '8B' in model else 'q4')
        check(load(loc/'config.json')['revision'] == seal['config']['revision'], 'wrong model')
        _, use, _, _, markers = read_scores(m, loc)
        check(use[old].all() and np.all(markers[old] != 0), 'unresolved markers')
        native = direct(z)
        plain = np.stack([native['native'], native['swap']], axis=1)
        report = {}
        for key, v in [('native', plain), ('dual', scores)]:
            report[key] = {k: metrics(v, ix[mask[ix[:, 0]]]) for k, mask in groups_for(parts)}
            report[key]["all_hand_matches"] = sensitivity(v, combinations(rows, y, parts == "hand"))
        f = flags[model] = outcomes(scores, hand)
        check(count(f['four']) == 9, 'hand replay')
        report["linked"] = linked(hand, f, full, labels, arm, values, markers[old])
        original = np.stack([val["original"] for val in values])
        report["batch_changes"] = count((np.sign(scores[full]) != np.sign(original))[
            np.isin(full, hand)])
        data['models'][model] = report
        traces[model] = dict(rows=hand.tolist(), margins=scores[hand].tolist(),
                             direct=plain[hand].tolist(), flags={k: v.tolist() for k,v in f.items()})
    order = ['Qwen3-VL-8B-Instruct', 'Qwen3.5-4B']
    x, b = [flags[name] for name in order]
    data['model_order'] = order
    data['overlap'] = {key: cross(x[key], b[key]) for key in x}
    out.mkdir()
    dump(out/'trace.json', traces)
    dump(out/'pairs.json', data)
    print(out/'pairs.json', data['coverage'], data['overlap']['four'])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('mq16', 'mq17', 'mq8', 'mq10', 'out'):
        parser.add_argument(name, type=Path)
    p = parser.parse_args()
    run(p.mq16, p.mq17, p.mq8, p.mq10, p.out)
