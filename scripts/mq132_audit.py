"""Independently verify MQ132 pair counts, exact tails and prompt concentration.

python -B scripts/mq132_audit.py MQ16 RUN BLIND_SHA RESULT RESULT_SHA NEW_JSON
Uses original strings and sources, scalar vote counts and binomial inversion.
No questions, predictions or images are exported.
"""
from collections import Counter, defaultdict
from math import comb
from pathlib import Path
import argparse
import numpy as np

from mq8_data import dump
from mq30_data import plan
from mq77_inputs import load
from mq77_policy import require
from mq101_audit import answers
from mq132_lock import ARMS
from mq132_score import frozen, CONTRASTS
from mq132_select import LISTS

same = np.testing.assert_array_equal


def inverted(n, r, k):
    """j specified hits fix j left and j right slots. Invert their binomial moments."""
    counts = [0]*(k+1)
    for j in reversed(range(k+1)):
        moment = comb(k, j)*comb(n-2*j, r-j) if 0 <= r-j <= n-2*j else 0
        counts[j] = moment-sum(comb(h, j)*counts[h] for h in range(j+1, k+1))
    require(min(counts) >= 0 and sum(counts) == comb(n, r), "inversion")
    return counts


def independent_null(v, blocks, observed):
    counts = [1]
    for rows, fixed, _ in blocks:
        n = sum(int(v[i] != 0) for i in rows)
        r = sum(int(v[i] == 1) for i in rows)
        k = sum(int(v[l] != 0 and v[h] != 0) for l, h in fixed)
        counts = np.convolve(np.array(counts, object), np.array(inverted(n, r, k), object)).tolist()
    return sum(counts[observed:])/sum(counts)


def reconstruct(text, sources, y, take):
    indices = defaultdict(list)
    for i, ok in enumerate(take):
        if ok:
            indices[text[i]].append(i)
    blocks = []
    for ix in indices.values():
        left, right = [[i for i in ix if y[i] == t] for t in (-1, 1)]
        fixed = [(a, b) for a, b in zip(left, right) if sources[a] != sources[b]]
        possible = [(a, b) for a in left for b in right if sources[a] != sources[b]]
        if possible:
            blocks.append((ix, fixed, possible))
    return blocks


def verify(counts, rows, pred):
    require(counts["n"] == len(rows), "edge count")
    if not rows:
        return
    for key, pair in pred.items():
        for j, v in enumerate(pair.T):
            dist = Counter((int(v[a]), int(v[b])) for a, b in rows)
            both, reverse = dist[-1, 1], dist[1, -1]
            repeated = dist[-1, -1]+dist[1, 1]
            missing = len(rows)-both-reverse-repeated
            ref = counts["counts"][key]
            same([ref[k][j] for k in ("both", "repeated", "reversed", "unanswered")],
                 [both, repeated, reverse, missing])


def concentration(blocks, pred, pos):
    edges = [b[pos] for b in blocks if b[pos]]
    lengths = np.asarray(list(map(len, edges)))
    totals = {k: np.asarray([sum(((v[i] == -1) & (v[j] == 1)).astype(int)
                                for i, j in group) for group in edges]) for k, v in pred.items()}
    big = lengths == lengths.max()
    changes = {}
    for key in CONTRASTS:
        a, b = key.split("-")
        delta = totals[a]-totals[b]
        changes[key] = dict(improved=(delta > 0).sum(0).tolist(),
                            degraded=(delta < 0).sum(0).tolist(),
                            largest_net=delta[big].sum(0).tolist(), remaining_net=delta[~big].sum(0).tolist(),
                            equal_prompt_pp=np.round(100*(delta/lengths[:, None]).mean(0), 4).tolist())
    return dict(prompts=len(edges), max_edges=int(max(lengths)), tied_at_max=int(big.sum()), changes=changes)


def main(source, root, pin, result, sha, out):
    report = load(result, sha)
    d, pred = frozen(root, pin)
    public, idx, _, _ = plan(source)
    text = [(public[i]["question"], tuple(public[i]["options"])) for i in d["ids"]]
    origin = [idx[i]["group"] for i in d["ids"]]
    y = answers(source, d["ids"])[0]
    blocks = reconstruct(text, origin, y, np.ones(len(y), bool))
    check = dict(n=len(y), votes_checked=len(y)*len(ARMS)*2)
    for name, pos in (("fixed", 1), ("exhaustive", 2)):
        edges = [e for b in blocks for e in b[pos]]
        panel = report[name]
        verify(panel["all"], edges, pred)
        for p, counts in panel["parts"].items():
            verify(counts, [(a, b) for a, b in edges if d["part"][a] == p], pred)
        for equal, section in ((True, "same_route"), (False, "cross_route")):
            verify(panel[section], [(a, b) for a, b in edges if (d["route"][a] == d["route"][b]) == equal], pred)
        for k in LISTS:
            for j, level in enumerate(("neither", "one", "both")):
                verify(panel["lists"][k][level],
                       [(a, b) for a, b in edges if int(d[k][a])+int(d[k][b]) == j], pred)
            sub = reconstruct(text, origin, y, d[k])
            verify(report["rematched"][k][name], [e for b in sub for e in b[pos]], pred)
        check[name] = concentration(blocks, pred, pos)
        for key, changes in check[name]["changes"].items():
            same(changes["equal_prompt_pp"], panel["all"]["equal_prompt"][key]["pct"])
    for k, z in pred.items():
        for j, v in enumerate(z.T):
            observed = report["fixed"]["all"]["counts"][k]["both"][j]
            stats = report["random"][k][j]
            require(stats["observed"] == observed and
                    stats["tail_ge"] == independent_null(v, blocks, observed), "exact tail")
            same(int((v == y).sum()), report["single"]["all"]["correct"][k][j])
    check.update(verified_tails=2*len(ARMS))
    dump(out, check)
    print(check["exhaustive"]["changes"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "root", "pin", "result", "sha", "out"):
        cli.add_argument(name, type=str if name in ("pin", "sha") else Path)
    main(**vars(cli.parse_args()))
