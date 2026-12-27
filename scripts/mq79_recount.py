"""Recount MQ79 decisions independently using raw maps, joints and A/B scores.

python -B scripts/mq79_recount.py RUN CAPTURE LOWER MQ72 NEW_JSON
For verification only. Does not write new proposals, scores or labels.
"""
import argparse
from itertools import product
from pathlib import Path
from statistics import median

import numpy as np
from mq8_data import read, dump, checked
from mq61_score import array
from mq77_inputs import load
from mq77_policy import require


def sign(x):
    return (1 if x > 0 else -1) if abs(x) > 1e-12 else 0


def joint(points, j, w, h):
    x, y, score = points[j]
    if 0 <= x < w and 0 <= y < h and score >= .5:
        return x, y
    return None


def mid(a, b):
    return tuple((x+y)/2 for x,y in zip(a, b))


def reference(joints, size, leg):
    w, h = size
    point = lambda j: joint(joints, j, w, h)
    def end(i):
        if leg:
            return mid(point(13+i), point(15+i))
        toe = [p for p in (point(17+3*i), point(18+3*i)) if p is not None]
        return mid(point(19+3*i), mid(toe[0], toe[-1]))
    a, b = end(0), end(1)
    face = [point(j) for j in (0, 3, 4)]
    direction = 0
    if all(face):
        direction = int(np.sign(face[0][0]-mid(*face[1:])[0]))
    return sorted([a, b]), (1 if a[0] < b[0] else -1), direction


def inverse(z, points, flip):
    h, w = z.shape
    r = max(1, round(.01*min(w, h)))
    values = []
    for x, y in points:
        x, y = min(round(x), w-1), min(round(y), h-1)
        if flip:
            x = w-1-x
        values.append(median(float(z[j, i]) for j, i in product(range(y-r, y+r+1),
                             range(x-r, x+r+1)) if 0 <= j < h and 0 <= i < w))
    return sign(values[1]-values[0])


def transport(v, m):
    return v if v == -m else 0


def verify_intervals(a, b, y, groups, record):
    # Reconstruct sums and counts by connected group, using a flat draw stream.
    pool = {k:[0, 0] for k in sorted(set(groups))}
    for x, z, target, key in zip(a, b, y, groups, strict=True):
        pool[key][0] += int(x == target)-int(z == target)
        pool[key][1] += 1
    delta, n = np.array(list(pool.values())).T
    state = np.random.default_rng(20261227)
    sims = []
    for _ in range(100):
        order = state.choice(len(pool), 100*len(pool)).reshape(100, -1)
        sims.extend(100*np.take(delta, order).sum(1)/np.take(n, order).sum(1))
    np.testing.assert_allclose(np.percentile(sims, [2.5, 97.5]), record["ci"], rtol=0, atol=1e-10)


def run(root, capture, lower, previous, out):
    hist = checked(lower, "raw.jsonl", "seal.json")
    pairs = load(root/"data/pair.json")
    meta = array(root/"data/meta.npz")
    scored = array(root/"scored/reference.npz")
    d = array(root/"decisions/decisions.npz")
    cohort = load(root/"decisions/audit.json")["rows"]["all"]
    scores = load(root/"scored/scores.json")
    alt = load(root/"scope.json")
    y = scored["y"]
    tools = {k:np.zeros(len(y), int) for k in
             ("H", "T", "C", "head", "right", "left", "low", "semantic", "swapped")}
    live, rev = np.zeros((2, len(y)), bool)
    inputs = 0
    weak = np.zeros(len(y), bool)
    subpixel = 0
    for j, (r, p) in enumerate(zip(read(capture/"scores.jsonl"), pairs, strict=True)):
        i = p["i"]
        f = hist[i-240]
        require(i == d["ix"][j] and r["sha"] == f["sha"], "photo pairing")
        xy, pose, head = reference(f["joints"][0], f["boxes"][0][2:], meta["part"][i] == "leg")
        np.testing.assert_allclose(xy, p["centers"], atol=1e-9, rtol=0)
        require(pose == meta["h"][i] and head == p["head"], "identity and head")
        pts = f["joints"][0]
        gap = abs(pts[0][0]-(pts[3][0]+pts[4][0])/2)
        if head and gap < 1:
            subpixel += 1
            weak[i] = bool(p["axis"])
        maps = np.load(capture/"maps"/f"{j}.npy", allow_pickle=False)
        c0, c1 = [inverse(z, xy, k) for k, z in enumerate(maps)]
        camera = c0 if c0 == c1 else 0
        def visual(v, k):
            (a,b),(x,z) = r["logits"][v][k:k+2]
            return sign(((b+x)-(a+z))/2)
        H, T = (transport(visual(0, k), visual(1, k)) for k in (0, 2))
        require([H,T,camera] == [d[k][j] for k in ("Hraw","Traw","Craw")], "alignment")
        inputs += sum(map(sum, r["tokens"]))
        request = p["axis"]
        if not request:
            continue
        live[i] = H*T != 0
        rev[i] = H*T == -1
        low = sign(xy[1][1]-xy[0][1])
        for name, raw in dict(H=H, T=T, C=camera, head=head, right=1, left=-1, low=low,
                              semantic=(H,T)[request-1], swapped=(T,H)[request-1]).items():
            if raw:
                second = (raw == p["sign"])
                tools[name][i] = pose if second else -pose
    np.testing.assert_array_equal(live, scored["available"])
    np.testing.assert_array_equal(rev, scored["reversal"])
    require(sum(rev) == cohort["counts"]["reverse"]["n"], "reversals")
    # Exhaust the answer patterns on reversals. Equal-direction rows cancel.
    require(sum(rev) <= 16, "enumeration budget")
    def count(k, gold):
        return int((tools[k][rev] == gold).sum())
    gaps = []
    for gold in product((-1,1), repeat=int(rev.sum())):
        fixed = max(count("H", gold), count("T", gold))
        gaps.append([sum(rev)-fixed, count("semantic",gold)-fixed])
    require(np.max(gaps,axis=0).tolist() == [cohort["upper"][k] for k in ("any_route","semantic")],
            "bound")
    independent = 0
    sensitivity = dict(nonzero_lt_one_px=subpixel, requested=int(weak.sum()),
                       live=int((weak & live).sum()))
    for model in ("q4", "q8"):
        old = array(previous/"predictions"/(model+".npz"))
        m = old["M"]
        pred = array(root/"scored"/(model+".npz"))
        all_scores = scores["models"][model]["scores"]["all"]
        for k, arm in tools.items():
            replay = np.where(live & (arm != 0), arm, m)
            np.testing.assert_array_equal(replay, pred[k])
            require(sum(replay == y) == all_scores["hits"][k], "main scores")
            independent += len(y)
            if k == "swapped":
                continue
            z = np.where(arm != 0, arm, m)
            for tag, mask in (("all", scored["all"]), ("rest", ~live & (tools["right"] != 0))):
                record = alt["models"][model][k][tag]
                correct = (z == y) & mask
                require(sum(correct) == record["hits"] and
                        sum(correct & (m != y)) == record["gain"] and
                        sum(mask & (z != y) & (m == y)) == record["harm"], "coverage")
            if k in ("C","head"):
                verify_intervals(z, m, y, scored["groups"], alt["models"][model][k]["all"])
        # Sensitivity only: retain M for nonzero subpixel head displacements.
        robust = np.where(weak, 0, tools["head"])
        sensitivity[model] = dict(main=int((np.where((robust != 0) & live, robust, m) == y).sum()),
                                  single=int((np.where(robust != 0, robust, m) == y).sum()))
        for k in ("M","swapped"):
            verify_intervals(pred["semantic"], pred[k], y, scored["groups"], all_scores["vs"][k])
    rec = dict(photos=len(pairs), tokens=inputs, reversal_patterns=len(gaps),
               main_outputs=independent, verified_intervals=8, simple_controls=16, sensitivity=sensitivity)
    dump(out, rec)
    print(rec)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "capture", "lower", "previous", "out"):
        cli.add_argument(name, type=Path)
    run(**vars(cli.parse_args()))
