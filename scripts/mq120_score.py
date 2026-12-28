"""Verify MQ120 blind decisions and report paired gains and exact support.

python -B scripts/mq120_score.py MQ90 MQ119 BLIND PIN NEW_JSON
Use only the historical training proxy. No new policy fits or selection.
"""
import argparse
from pathlib import Path

import numpy as np

from mq8_data import digest, dump
from mq61_score import array
from mq77_inputs import MODELS, load, seal
from mq77_policy import require, sign
from mq90_score import paired, SEED
from mq118_score import statistics, assignment, truth
import mq120_decode as decoder

PAIRS = ("U-S", "U-R", "U-M", "M-S", "R-S")
OLD_RESULTS = "47a6d2ea739359548c3786ee27a51ec36867936064c73c4731fe5ef75b9ce303"
same = np.testing.assert_array_equal


def frozen(root, pin, last):
    info = seal(root, pin)
    require(info["previous"] == decoder.LAST and info["code"] == digest(Path(decoder.__file__))
            and info["plan"] == digest(decoder.PLAN), "decision seal")
    d = array(root/"votes.npz")
    old, rows, versions = decoder.previous(last)
    require(info["versions"] == versions, "versions")
    for k in ("S", "R", "D", "R_tokens", "S_tokens", "query", "state", "name", "panel", "sha", "review"):
        same(d[k], old[k])
    return d, rows


def strata(d, mask, j):
    out = []
    for p in decoder.PANELS:
        if not (mask & (d["panel"] == p)).any():
            continue
        ids = np.flatnonzero(mask & (d["panel"] == p) & d["proposed"][:, j])
        k = int(d["accept"][ids, j].sum())
        same(k, d["strong"][ids, j].sum())
        out.append((ids, k))
    return out


def possible(change, groups, chosen):
    """Score changes are +/-1 on proposed, explicitly non-tied reversals."""
    upper, freedom = 0, 0
    for g, k in groups:
        require(np.isin(change[g], (-1, 1)).all(), "non-binary action")
        upper += 2*min(k, int((change[g] == 1).sum()))-k
        freedom += int(0 < k < len(g))
    result = assignment(change, groups, chosen)
    same(upper, max(map(int, result["counts"])))
    return dict(result, movable_groups=freedom, upper=upper,
                variable_result=len(result["counts"]) > 1)


def outcomes(d, y, ids, j):
    use = d["review"] & ids
    u, v = sign(d["margins"][use, j]).T
    letters = dict(AA=int(((u < 0) & (v > 0)).sum()), BB=int(((u > 0) & (v < 0)).sum()),
                   AB=int(((u < 0) & (v < 0)).sum()), BA=int(((u > 0) & (v > 0)).sum()),
                   tied=int(((u == 0) | (v == 0)).sum()))
    same(sum(letters.values()), use.sum())
    pick = ids & d["accept"][:, j]
    delta = (d["R"][:, j] == y).astype(int) - (d["S"][:, j] == y)
    exact = possible(delta, strata(d, ids, j), pick)
    metrics = {a: paired(d[a[0]][ids, j], d[a[2]][ids, j], y[ids], d["name"][ids]) for a in PAIRS}
    same(exact["actual"], metrics["U-S"]["net"])
    missed = ids & d["proposed"][:, j] & ~pick
    saved = int((delta[missed] < 0).sum())
    lost = int((delta[missed] > 0).sum())
    same([saved, lost], [metrics["U-R"]["gain"], metrics["U-R"]["harm"]])
    return dict(proposals=int((d["proposed"][:, j] & ids).sum()), accepted=int(pick.sum()),
                accepted_nouns=len(set(d["name"][pick])), avoided_harms=saved, lost_gains=lost,
                vs_strength_mismatches=int((d["U"][ids, j] != d["M"][ids, j]).sum()),
                letters=letters, random=exact, paired=metrics)


def main(root, last, blind, pin, out):
    d, rows = frozen(blind, pin, last)
    old = load(last/"results.json", OLD_RESULTS)["panels"]
    y = truth(root, d, rows)
    results = {}
    masks = {p: d["panel"] == p for p in decoder.PANELS}
    masks.update(all=np.ones(len(y), bool), outside=d["panel"] != "source")
    for name, ids in masks.items():
        stats = {a: statistics(d[a][ids], y[ids]) for a in "SRUM"}
        if name in old:
            for a in "SR":
                require(stats[a] == old[name]["outcomes"][a], "historical counts")
        table = {m: outcomes(d, y, ids, j) for j, m in enumerate(MODELS)}
        results[name] = dict(n=int(ids.sum()), review=int((ids & d["review"]).sum()),
                             nouns=len(set(d["name"][ids])), outcomes=stats, models=table)
    dump(out, dict(blind=pin, seed=SEED, bootstrap=10000, evidence_verified=False, panels=results))
    print(results["all"]["outcomes"])
    print(digest(out))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in "root last blind pin out".split():
        parser.add_argument(name, type=str if name == "pin" else Path)
    main(**vars(parser.parse_args()))
