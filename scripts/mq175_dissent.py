"""Explain MQ175 majority changes by dissent patterns, using frozen hits.

python -B scripts/mq175_dissent.py RUN BLIND_PIN SCORE_PIN NEW_JSON
Post-score decomposition only. No new policy, training data or label access.
"""
import argparse
from collections import Counter
from itertools import combinations
from pathlib import Path
import numpy as np
from mq77_inputs import load, seal
from mq77_policy import require
from mq175_lock import frozen, compact
from mq175_score import scoring_code


def cells(tickets, full, good):
    """Reconstruct the two majority counts across each complete rotation."""
    require(tickets.shape == (len(full), 3) and full.shape == good.shape and
            np.isin(full, [-1, 1]).all() and np.isin(tickets, [-1, 0, 1]).all(),
            "shared decisions")
    table = {}
    for row, t, right in zip(tickets, full, good):
        disagree = int(sum(row == -t))
        empty = int(sum(row == 0))
        key = (disagree, empty)
        x = table.setdefault(key, Counter())
        x["tool_right" if right else "tool_wrong"] += 1
        # Count alternatives matching the true side. If T is right a pair
        # needs only one correct reviewer. Otherwise it needs both.
        hits = 3-disagree-empty if right else disagree
        sync = int(right) + 2*int(hits >= 2)
        together = hits*(hits-1)//2
        stagger = together + (hits*(3-hits) if right else 0)
        x["stagger"] += stagger
        x["sync"] += sync
        x["fixed"] += stagger*int(not right)
        x["harmed"] += (3-stagger)*int(right)
    names = ("tool_right", "tool_wrong", "stagger", "sync", "fixed", "harmed")
    return [dict(dissent=d, empty=e, **{k: t[k] for k in names})
            for (d, e), t in sorted(table.items())]


def run(root, pin, score, out):
    x, _, ans, _, _ = frozen(root/"blind", pin)
    path = root/"scored"
    meta = seal(path, score)
    require(meta["parent"] == pin and meta["code"] == scoring_code(), "parent")
    results = load(path/"results.json")
    hits = np.load(path/"hit.npy", allow_pickle=False)
    table = {}
    for name, mask in (("eligible", x["active"]), ("marked", x["active"] & x["paired"]),
                       ("direct", x["active"] & ~x["paired"])):
        t = ans["Full"][mask, 0, 0]
        group = {}
        for key in ("X", "L", "D"):
            alt = ans["raw_"+key][mask, 0]
            rows = cells(alt, t, hits[mask, 0])
            values = results["strata"][name]["comparisons"][key+"_stagger2"]
            expected = [*values[0][:3], values[1][0]]
            require([sum(r[k] for r in rows) for k in
                     ("stagger", "fixed", "harmed", "sync")] == expected, "pair arithmetic")
            group[key] = rows
        table[name] = group
    cross = {}
    for k in ("L", "X"):
        sums = Counter()
        use = x["active"]
        t = ans["Full"][use, 0, 0]
        ok = hits[use, 0]
        d, m = (ans["raw_"+j][use, 0] for j in ("D", k))
        for i, j in combinations(range(3), 2):
            # With two reviewers and one tool vote, the difference in
            # majority hits is a product of two changes in reviewer hits.
            y = np.where(ok, t, -t)
            gap = (d == y[:, None]).astype(int) - (m == y[:, None])
            delta = gap[:, i]*gap[:, j]*np.where(ok, 1, -1)
            for side, mask in (("right", ok), ("wrong", ~ok)):
                sums[side+"_gain"] += int(sum(delta[mask] > 0))
                sums[side+"_loss"] += int(sum(delta[mask] < 0))
        r = results["contrasts"][k+"_mixed"]["majority"]
        require(sum(sums[u+"_gain"]-sums[u+"_loss"] for u in ("right", "wrong"))
                == r["net"], "crossed product")
        cross[k] = dict(sums)
    compact(out, dict(cells=table, crossing=cross))
    print("X reviewers", table["eligible"]["X"])
    print("crossed", cross)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("pin")
    parser.add_argument("score")
    parser.add_argument("out", type=Path)
    run(**vars(parser.parse_args()))
