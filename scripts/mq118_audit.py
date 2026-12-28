"""Recount fixed MQ118 decisions and allocation masses from sealed source archives.

python -B scripts/mq118_audit.py MQ90 RUN RESULTS_SHA MQ57 MQ58 MQ59 MQ60 MQ87 \
    D4 D8 L4 L8 W4 W8 T4 T8 CAP87 NEW
Uses scalar logit arithmetic and row-wise dynamic programming, without the policy builder.
"""
import argparse
import math
from pathlib import Path

import numpy as np

from mq8_data import digest, dump, read
from mq77_inputs import load
from mq77_policy import require
from mq90_auto import LABELS
from mq106_inputs import POSE
from mq114_audit import counts
from mq118_score import frozen

same = np.testing.assert_array_equal
NAMES = ("source", "transfer", "crossed")


def decode(record, direct, polarity=1):
    def margin(z):
        if direct:
            return z[1]-z[0]
        return math.log((math.exp(z[8])+math.exp(z[9]))/(math.exp(z[6])+math.exp(z[7])))
    a, b = record["scores"][:2]
    s = (margin(a)-margin(b))/2
    return (0 if abs(s) <= 1e-12 else polarity*(1 if s > 0 else -1)), sum(record["tokens"][:2])


def refresh(paths, rows):
    first, orig, weak, second, third, *runs = paths
    archive = [load(root/"pose/joints.json", pin) for root, pin in zip((first, second, third), POSE)]
    raw = [read(r/"scores.jsonl") for r in runs[:-1]]
    raw += [read(runs[-1]/m/"scores.jsonl") for m in ("q4", "q8")]
    lookups = []
    for root, code in ((orig/"geometry", "L"), (weak/"inputs", "W"), (second/"pose", "T")):
        lookup = {}
        for j, job in enumerate(load(root/"jobs.json")):
            k = job["i"]
            key = (k, bool(job["points"]))
            if key not in lookup:
                lookup[key] = []
            lookup[key].append((j, job))
        lookups.append(lookup)
    cases = []
    for i, r in enumerate(rows):
        block = NAMES.index(r["panel"])
        index = r["i"]
        limb = archive[block][index]
        require(limb["sha"] == r["sha"], "pose")
        wrists = limb["joints"][9:11]
        valid = [0 <= x < r["size"][0] and 0 <= y < r["size"][1] for x, y, _ in wrists]
        keep = [ok and w[2] >= .5 for w, ok in zip(wrists, valid)]
        single = sum(keep) == 1
        score = wrists[keep.index(True)][2] if single else None
        same(single, abs(r["state"]) == 1)
        if single:
            require(score == r["confidence"] and 2*keep.index(True)-1 == r["state"], "wrist side")
        pair = all(valid) and wrists[0][0] != wrists[1][0] and any(keep)
        primary = pair and not single
        available = pair and single and block != 2
        require(primary == bool(r["primary"]) and available == bool(r["weak"]), "pair scope")
        direct, marked = [], []
        for m in range(2):
            if block == 0:
                record = raw[m][index]
            elif block == 1:
                (j, _), = lookups[2][index, False]
                record = raw[6+m][j]
            else:
                record = raw[8+m][index]["arms"]["D"]
            direct.append(decode(record, True))
            if not (primary or available):
                marked.append(direct[-1])
                continue
            if block == 2:
                record = raw[8+m][index]["arms"]["L"]
            else:
                grid = 2 if block == 1 else int(single)
                pts = sorted(w[:2] for w in wrists)
                matches = [j for j, job in lookups[grid][index, True] if job["points"] == pts]
                require(matches, "recovered point pair")
                # MQ58 and MQ59 can contain the same coordinates under different arms.
                # The original frame is always scheduled before any transformed copy.
                record = raw[(grid+1)*2+m][matches[0]]
            marked.append(decode(record, False, 1 if wrists[0][0] < wrists[1][0] else -1))
        base = [(r["state"], 0)]*2 if single else marked
        cases.append(dict(score=score, panel=r["panel"], direct=direct, marked=marked, base=base))
    pick = set()
    for panel, k in zip(NAMES, (8, 19, 3)):
        pool = [(r["score"], rows[i]["sha"], i) for i, r in enumerate(cases)
                if r["panel"] == panel and r["score"] is not None]
        pick.update(i for _, _, i in sorted(pool)[:k])
    return cases, pick


def check(cases, pick, d, y, res):
    profits = {}
    n = volumes = 0
    for a in ("S", "D", "F", "C", "W", "WF"):
        data = []
        for i, r in enumerate(cases):
            if a.startswith("W") and r["panel"] == "crossed":
                data.append([(0, 0)]*2)
            elif a == "D" or (r["score"] is not None and (a == "F" or a == "C" and i in pick)):
                data.append(r["direct"])
            elif r["score"] is not None and (a == "WF" or a == "W" and i in pick):
                data.append(r["marked"])
            else:
                data.append(r["base"])
        v, cost = np.asarray(data).transpose(2, 0, 1)
        same(v, d[a])
        same(cost, d[a+"_tokens"])
        n += 2*(len(cases)-(68 if a.startswith("W") else 0))
        hits = v == y[:, None]
        profits[a] = np.column_stack((hits, hits.sum(1) > 0, hits.sum(1) == 2)).astype(int)
    same(d["selected"], [i in pick for i in range(len(cases))])
    for name, report in res["panels"].items():
        parts = {"all": NAMES, "paired": NAMES[:2]}.get(name, (name,))
        mask = np.isin(d["panel"], parts)
        for key, ix in (("all", mask), ("single", mask & d["single"]), ("selected", mask & d["selected"])):
            for a, row in report[key]["scores"].items():
                pos = profits[a][ix].sum(0)
                same(pos[:2], row["correct"])
                require(sum(ix)-pos[2] == row["failed_together"] and
                        pos[3] == row["correct_together"], "shared failures")
                same((d[a][ix] == 0).sum(0), row["unanswered"])
            for label, row in report[key]["paired"].items():
                a, b = label.split("-")
                delta = profits[a][ix]-profits[b][ix]
                for stat, value in (("gain", 1), ("harm", -1)):
                    saved = [row[k][stat] for k in res["field_order"]] if key == "all" else row[stat]
                    same((delta == value).sum(0), saved)
        groups = [np.flatnonzero(d["single"] & (d["panel"] == p)) for p in parts]
        for label, records in report["random"].items():
            a, b = {"C-S": ("F", "S"), "W-S": ("WF", "S"), "W-C": ("WF", "F")}[label]
            for j, key in enumerate(res["field_order"]):
                delta = profits[a][:, j]-profits[b][:, j]
                freq = counts(groups, delta, d["selected"])
                require({str(x): str(k) for x, k in freq.items()} == records[key]["counts"], "exact mass")
                volumes += 1
    return n, volumes


def main(root, run, pin, paths):
    *sources, out = paths
    require(not out.exists(), "existing receipt")
    res = load(run/"results.json", pin)
    d, rows = frozen(run, res["blind"])
    y = np.array([v["y"] for v in load(root/"corrected/labels.json", LABELS)])
    cases, pick = refresh(sources, rows)
    n, volumes = check(cases, pick, d, y, res)
    summary = dict(results=pin, code=digest(Path(__file__)), decisions=n,
                   token_counts=n, selected=len(pick), distributions=volumes)
    dump(out, summary)
    print(summary)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("run", type=Path)
    cli.add_argument("pin")
    cli.add_argument("paths", nargs=15, type=Path)
    main(**vars(cli.parse_args()))
