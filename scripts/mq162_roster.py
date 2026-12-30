"""MQ162 label-free inventory and matched-image substitutions.

python -B scripts/mq162_roster.py TRAIN16 BLIND161 NEW_DIR
Reads the pre-existing training plan and sealed observations. No answer files.
"""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

from mq8_data import digest, dump
from mq16_features import prompt
from mq30_data import plan, components
from mq61_score import array
from mq77_inputs import load, seal
from mq77_policy import require
from mq158_score import components as split_groups
from mq161_evidence import FIT, PRIOR, same
from mq161_lock import signature

BLIND = "045e16b0f586251f60ce6209271af8d05fd981e1e6a8f4aa0e580a3ee84551bd"
REPORT = Path(__file__).resolve().parents[1]/"reports/mq162_views"
SIZES = dict(direct=58, geometry=150, single=70, original=223)


def match(rows, index, eligible):
    """Cyclic permutation within an identical prompt. Exclude any source reuse."""
    require(len(rows) == len(index) == len(eligible), "selection size")
    pools = defaultdict(list)
    for i, (r, t) in enumerate(zip(rows, index, strict=True)):
        if eligible[i]:
            pools[r["question"], tuple(r["options"]), t["fold"]].append(i)
    donor = np.full(len(rows), -1, int)
    anchor = donor.copy()
    for ix in pools.values():
        if len(ix) < 2:
            continue
        require(len({rows[i]["sha"] for i in ix}) == len(ix) ==
                len({index[i]["group"] for i in ix}), "non-distinct photo or source")
        donor[ix] = ix[1:]+ix[:1]
        anchor[ix] = ix[0]
    active = np.flatnonzero(donor >= 0)
    same(np.sort(donor[active]), active)
    require((donor[active] != active).all(), "fixed point")
    return donor, anchor


def profile(donor, anchor, mask, branch, group):
    active = np.flatnonzero((donor >= 0) & mask)
    counts = Counter(anchor.tolist())
    choices = [counts[anchor[j]]-1 for j in active]
    return dict(n=len(active), skipped=int(mask.sum())-len(active),
                prompts=len(set(anchor[active])), groups=len(set(group[active])),
                options=int(sum(choices)), ranges={str(k): int(v) for k, v in Counter(choices).items()},
                donors=dict(Counter(branch[donor[active]].tolist())))


def prepare(source, previous, out):
    require(load(source/"fit/seal.json", FIT)["inputs"] == digest(source/"plan/seal.json"), "split")
    parent = seal(previous, BLIND)
    require(parent["fit"] == PRIOR and parent["code"] == signature(), "MQ161")
    rows, index, folds, parts = plan(source)
    require(all(len({prompt(r, k) for k in ("native", "text", "h", "r", "v")}) == 1
                for r in rows), "prompt drift")
    d = array(previous/"observations.npz")
    ids = d["ids"]
    require(len(ids) == 609 and np.all(np.diff(ids) > 0) and ids[0] >= 0
            and ids[-1] < len(rows) == 1072, "cohort")
    same(folds[ids], d["fold"])
    same(parts[ids], d["part"])
    same([rows[i]["sha"] for i in ids], d["sha"])
    same([index[i]["group"] for i in ids], d["source"])
    same(components(rows, index)[ids], d["group"])
    g = split_groups(rows, index, folds)
    require(len(set(g)) == 601 and len(set(g[ids])) == 484 and np.all(abs(d["base"]) == 1),
            "groups or answers")
    all_rows = np.ones(len(rows), bool)
    branch = np.full(len(rows), "outside", dtype="U24")
    branch[ids] = d["kind"]
    for k, n in SIZES.items():
        require((branch == k).sum() == n, "route count")
    direct = branch == "direct"
    donor, pool = match(rows, index, all_rows)
    local, sub = match(rows, index, direct)
    stats = dict(all_rows=profile(donor, pool, all_rows, branch, g),
                 direct=profile(donor, pool, direct, branch, g),
                 strict=profile(local, sub, direct, branch, g),
                 folds=np.bincount(folds[direct], minlength=4).tolist(),
                 parts=dict(Counter(parts[direct].tolist())))
    out.mkdir()
    np.savez(out/"panel.npz", ids=ids, folds=folds, part=parts, group=g, base=d["base"],
             branch=branch, donor=donor, pool=pool, local=local, sub=sub)
    dump(out/"coverage.json", stats)
    dump(out/"seal.json", dict(protocol=digest(REPORT/"protocol.md"), code=digest(Path(__file__)),
                                parent=BLIND, source=FIT, files={p.name: digest(p) for p in out.iterdir()}))
    print(stats)
    print("roster", digest(out/"seal.json"))


def panel(root, pin):
    meta = seal(root, pin)
    require(meta["protocol"] == digest(REPORT/"protocol.md") and meta["code"] == digest(Path(__file__))
            and meta["parent"] == BLIND and meta["source"] == FIT, "plan version")
    return array(root/"panel.npz")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("paths", nargs=3, type=Path)
    prepare(*cli.parse_args().paths)
