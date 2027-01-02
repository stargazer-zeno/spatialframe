"""Recount MQ176 from raw 14-word scores and original image records.

python -B scripts/mq176_audit.py RUNS RUN DECISION_PIN NEW_JSON [--score SCORE_PIN]
Without --score the audit opens no hits. With it only the historic hit mask
is used to recover sides. No additional reference decoding occurs.
"""
import argparse
from collections import Counter
from hashlib import sha256
import math
from pathlib import Path
import numpy as np
from mq8_data import dump, read
from mq8_vlm import tag
from mq33_inputs import image
from mq77_inputs import load, seal
from mq77_policy import require
from mq138_audit import coefficient_tail
from mq150_data import run, same, sealed, MIRROR
from mq176_roster import IMAGES
from mq176_readout import frozen
from mq176_score import versions

NAMES = ("Full", "L", "R", "B", "J", "U", "V")


def word(line, i):
    a, b = line[i:i+2]
    return max(a, b)+math.log1p(math.exp(-abs(a-b)))


def vote(x):
    return int(x > 1e-12) - int(x < -1e-12)


def independent(row, order):
    """Sum per candidate before differencing. No palette helper from the decoder."""
    a = row["values"]
    sides = [[], []]
    pool = [[], []]
    red, blue, single = [], [], []
    for swap in (0, 1):
        # Red is painted on screen slot 'swap'. Put the two colour
        # scores and the two verification scores into matching slots.
        ordinary = a["L"]["scores"][swap]
        red.append(word(a["R"]["scores"][swap], 10)-word(a["R"]["scores"][swap], 12))
        blue.append(word(a["B"]["scores"][swap], 10)-word(a["B"]["scores"][swap], 12))
        sides[swap].append(word(ordinary, 6))
        sides[1-swap].append(word(ordinary, 8))
        pool[swap].append(red[-1])
        pool[1-swap].append(blue[-1])
        single.append(pool[1][-1]-pool[0][-1])
    c = [r-l for l,r in zip(*sides, strict=True)]
    delta = [sum(c)/2, red[1]-red[0], blue[0]-blue[1],
             (sum(pool[1])-sum(pool[0]))/2, *single]
    tickets = [order*vote(v) for v in delta]
    flags = [vote(c[0])*vote(c[1]) < 0, tickets[1]*tickets[2] < 0,
             tickets[4]*tickets[5] < 0]
    return tickets, flags, c, [red, blue]


def check_inputs(root, data, stamps):
    src = run(root, "91_internvl")/"inputs"
    seal(src, IMAGES)
    images = {r["i"]:r for r in load(src/"rows.json")}
    for i, stamp in zip(data["ids"][data["ix"]], stamps, strict=True):
        r = images[i]
        with image(r["photo"]) as img:
            same(stamp["rgb"], [sha256(tag(img, r["xy"], t).tobytes()).hexdigest() for t in (0, 1)])
        q, limb = r["question"], r["part"]
        text = dict(L=f"{q}\nIdentify the {limb} by the color of the ring on it. Respond with a single color word.")
        for k, color in (("R", "red"), ("B", "blue")):
            text[k] = (f"{q}\nIs the {limb} marked by the {color} ring the answer to "
                       "the question above? Respond with Yes or No.")
        require({k:sha256(v.encode()).hexdigest() for k,v in text.items()} == stamp["texts"],
                "prompt reconstruction")


def blind(root, folder, pin):
    x = frozen(folder/"blind", pin)
    parent = load(folder/"blind/seal.json", pin)
    seal(folder/"panel", parent["panel"])
    d, routes, hist = sealed(run(root, "138_integrated"), MIRROR)
    for k in ("ids", "group", "sha", "part"):
        same(x[k], d[k])
    same(x["full"], hist["Full"][:, :2])
    ix = [i for i, r in enumerate(routes["Full"]) if r["kind"] == "original"]
    same(x["ix"], ix)
    same(x["h"], [routes["Full"][i]["order"] for i in ix])
    stamps = load(folder/"panel/stamps.json")
    check_inputs(root, x, stamps)
    coverage = load(folder/"blind/coverage.json")["models"]
    predictions = np.repeat(hist["Full"][:, :2, None], 7, 2)
    for j, model in enumerate(("q4", "q8")):
        seal(folder/model, parent["captures"][j])
        rows = read(folder/model/"scores.jsonl")
        replay = []
        for n, (row, i) in enumerate(zip(rows, ix, strict=True)):
            require(row["stamp"] == stamps[n] and row["i"] == n, "row")
            answer, flags, col, ver = independent(row, int(x["h"][n]))
            predictions[i, j, 1:] = answer
            same(flags, x["new_flags"][n, j])
            np.testing.assert_allclose(col, x["new_color"][n, j], atol=1e-10)
            np.testing.assert_allclose(ver, x["new_yes"][n, j], atol=1e-10)
            length = [row["values"][k]["tokens"] for k in "LRB"]
            replay.append([sum(a) for a in length]+[sum(length[1]+length[2]),
                           length[1][0]+length[2][0], length[1][1]+length[2][1]])
        same(replay, x["new_fees"][:, j])
        fees = np.array(replay).sum(0)
        unmodified = np.ones(609, bool)
        unmodified[ix] = False
        for k, total in zip(NAMES[1:], fees, strict=True):
            z = coverage[model]["work"][k]
            same([z["tokens"], z["tokens609"], z["inputs"], z["inputs609"]],
                 [total, total+x["fees"][unmodified, j+1].sum(),
                  892 if k == "J" else 446, 1020 if k == "J" else 574])
    same(x["answer"], predictions)
    return x, dict(images=len(ix), rgb=len(ix)*2, model_inputs=2*6*len(ix),
                   decisions=int(predictions.size), retained=609-len(ix), fees=12)


def region(groups):
    _, ix, sizes = np.unique(groups, return_inverse=True, return_counts=True)
    gen = np.random.default_rng(20270102)
    mat = np.array([np.bincount(gen.integers(len(sizes), size=len(sizes)), minlength=len(sizes))
                    for _ in range(10000)], dtype=np.int16)
    return ix, mat, mat@sizes


def recount(x, folder, parent, score, raw):
    path = folder/"scored"
    check = seal(path, score)
    require(check["parent"] == parent and check["code"] == versions(), "score parent")
    z = load(path/"results.json")
    hit = np.load(path/"hits.npy", allow_pickle=False)
    require((abs(x["full"]) == 1).all() and hit.dtype == bool, "historic hits")
    gold = np.where(hit[:, 0], x["full"][:, 0], -x["full"][:, 0])
    same(hit, gold[:, None] == x["full"])
    use = np.zeros(len(gold), bool)
    use[x["ix"]] = True
    masks = dict(all=use | ~use, selected=use, unchanged=~use)
    for part in ("hand", "leg", "foot"):
        masks[part] = use & (x["part"] == part)
    tests, rows, ps = 0, 0, []
    for key, m in masks.items():
        block = z["scopes"][key]
        grp = x["group"][m]
        same([block["n"], block["groups"]], [sum(m), len(set(grp))])
        values = x["answer"][m]
        good = values == gold[m, None, None]
        if key in ("all", "selected"):
            idx, mat, denom = region(grp)
        for a, name in enumerate(NAMES):
            together = good[:, :, a].sum(1)
            joint = block["joint"][name]
            same([joint["missed"], joint["explicit_wrong"], joint["both_correct"]],
                 [(together == 0).sum(), ((together == 0) & (values[:, :, a] != 0).all(1)).sum(),
                  (together == 2).sum()])
            for j, model in enumerate(("q4", "q8")):
                row = block["models"][model][name]
                same([row["correct"], row["empty"]], [good[:, j, a].sum(), (values[:, j, a] == 0).sum()])
                for b in [0, 1]:
                    if b == a:
                        continue
                    rows += 1
                    stat = row["vs_"+NAMES[b]]
                    delta = good[:, j, a].astype(int)-good[:, j, b]
                    same([stat[k] for k in ("fixed", "harmed", "net", "changed", "both_missed")],
                         [(delta == 1).sum(), (delta == -1).sum(), sum(delta),
                          (values[:, j, a] != values[:, j, b]).sum(),
                          (~good[:, j, a] & ~good[:, j, b]).sum()])
                    if key in ("all", "selected"):
                        change = np.bincount(idx, weights=delta).astype(int)
                        p = coefficient_tail(delta, grp)
                        if key == "all" and a == 2 and b == 1:
                            ps.append((p, stat["holm"]))
                        same(stat["p"], p)
                        same(stat["interval_pp"], np.percentile(100*(mat@change)/denom, [2.5, 97.5]))
                        tests += 1
    (p, adjusted), (q, second) = sorted(ps)
    same([adjusted, second], [min(1., 2*p), min(1., max(q, 2*p))])
    for j, model in enumerate(("q4", "q8")):
        err = x["answer"][use, j, 1] != gold[use]
        for k, f in zip(("L", "RB", "UV"), x["new_flags"][:, j].T, strict=True):
            cnt = Counter(zip(err.tolist(), f.tolist()))
            r = z["warnings"][model][k]
            same([r["marked"], r["caught"], r["false_alarm"], r["missed"]],
                 [sum(f), cnt[True, True], cnt[False, True], cnt[True, False]])
    raw.update(paired=rows, intervals=tests, resamples=10000, holm=2, warnings=6)


def audit(root, folder, pin, out, score=None):
    data, raw = blind(root, folder, pin)
    if score is not None:
        recount(data, folder, pin, score, raw)
    dump(out, raw)
    print(raw)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "folder", "pin", "out"):
        cli.add_argument(k, type=str if k == "pin" else Path)
    cli.add_argument("--score")
    audit(**vars(cli.parse_args()))
