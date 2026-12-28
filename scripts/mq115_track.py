"""Build the MQ115 candidate union and seal its unseen views, without answers.

python -B scripts/mq115_track.py MQ33 MQ49 MQ65 MQ66 MQ80 MQ93 MQ114 MQ91 NEW
Only coverage.json is publishable.
"""
import argparse
import math
from pathlib import Path

import numpy as np

from mq8_data import digest, dump, read
from mq8_vlm import tag
from mq31_chains import extract, endpoints, locate, prompt
from mq33_inputs import image
from mq39_track import link, unique
from mq61_score import array
from mq65_data import CROSS
import mq66_predict as old
from mq77_inputs import load, seal, MODELS
from mq77_policy import require
from mq80_score import FROZEN
from mq93_fit import design
from mq105_prepare import SOURCES
from mq111_capture import stamp
from mq114_score import frozen

PLAN = Path(__file__).resolve().parents[1]/"reports/mq115_track/protocol.md"
REC = "f5fd625320d9f02792175fb0c6bae079162803b22d72c45a462afa24b1f8b1be"
HIST = "306f7300be6a9f085033886ae980de5fdf25118367eb6261db8b19bc9e1d7f0b"
SCALE = "b588b1ba20baffaa15240cdda3e6320c4656010d4a0a79ef6dd2a88408b64d5e"


def centers(pose, size, part):
    a, b = endpoints(extract(pose, size, "coco133"), part)
    return [tuple((x+y)/2 for x, y in zip(u, v)) if u and v else None for u, v in zip(a, b)]


def retained(before, after, size):
    if not any(before):
        return False
    for j, p in enumerate(before):
        if p is not None and not (math.dist(p, after[j]) <= .05*math.hypot(*size)
                                  and math.dist(p, after[j]) < math.dist(p, after[1-j])):
            return False
    return True


def candidate(poses, j, size, part):
    if j is None:
        return (), 0
    xy, meta = locate([extract(poses[j], size, "coco133")], size, part, "middle", resolved=True)
    return xy, 1-2*meta["left_index"] if xy else 0


def render(row):
    photo = image(row["photo"])
    text = prompt(row["question"], row["part"])
    return [(tag(photo, row["xy"], j), text) for j in (0, 1)]


def history(cross, banks, rec, depth, prior, last, c):
    seal(cross/"blind", CROSS)
    seal(banks/"data", old.PINS["data"])
    seal(depth/"freeze", FROZEN)
    seal(depth/"scored", HIST)
    scale = frozen(last/"blind", SCALE)
    b = design(prior/"input")
    take = b["part"] != "hand"
    for k in ("ids", "group", "part", "h"):
        np.testing.assert_array_equal(c[k], b[k][take])
        np.testing.assert_array_equal(c[k], scale[k])
    data = {k: c[k] for k in ("ids", "part", "group", "side", "visible")}
    data["gap"] = c["h"] == 0
    cues = array(depth/"freeze/cues.npz")
    np.testing.assert_array_equal(b["group"][cues["ix"]], cues["group"])
    change = np.zeros(len(take), int)
    change[cues["ix"]] = cues["C"]*cues["mult"]
    require(np.count_nonzero(change) == 64 and not change[take][data["gap"]].any(), "depth")
    for key in MODELS:
        bank = array(banks/"data"/(key+"_bank.npz"))
        pred = old.predict(c, bank)
        ref = array(rec/"predictions"/(key+".npz"))
        for arm in ("D", "F", "Q", "S", "P", "V"):
            np.testing.assert_array_equal(pred[arm], ref[arm])
            data[key+arm] = ref[arm]
        for name, k in (("question", "g"), ("frame", "h")):
            saved = array(cross/"blind"/(name+"_"+key+".npz"))
            for a, v in (("index", c["ids"]), ("h", c[k]), ("u", bank[name])):
                np.testing.assert_array_equal(saved[a], v)
        hist = array(depth/"scored"/(key+".npz"))
        np.testing.assert_array_equal(hist["M"], b[key+"_M"])
        np.testing.assert_array_equal(hist["C"], np.where(change, change, hist["M"]))
        np.testing.assert_array_equal(scale[key+"M"], hist["M"][take])
        np.testing.assert_array_equal(scale[key+"R"], pred["F"])
        for a, v in (("M", hist["M"][take]), ("K", hist["C"][take])):
            np.testing.assert_array_equal(v[data["gap"]], ref["D"][data["gap"]])
            data[key+a] = v
        data[key+"more"] = b[key+"_more"][take]
    return data


def strata(d, pool):
    for part in ("foot", "leg"):
        for v in range(3):
            mask = pool & (d["part"] == part) & (d["visible"] == v)
            if mask.any():
                yield part+str(v), np.flatnonzero(mask)


def filters(d):
    q, t = d["question"], d["track"]
    a = t & d["keep"]
    result = dict(Q=q, T=t, A=a, X=q | a)
    for arm in ("A", "T", "X"):
        choose = np.zeros(len(a), bool)
        for _, ix in strata(d, q | t):
            order = np.lexsort((d["ids"][ix], -d["quality"][ix]))
            choose[ix[order[:sum(result[arm][ix])]]] = True
        result["G"+arm] = choose
    return result


def prepare(lower, cross, banks, rec, depth, prior, last, base, out):
    seal(lower/"data", old.CAP)
    seal(base/"inputs", SOURCES["index"])
    meta = seal(rec/"predictions", REC)
    require(meta["code"] == digest(Path(old.__file__)) and meta["cap"] == old.CAP, "recovery")
    c = array(rec/"predictions/masks.npz")
    d = history(cross, banks, rec, depth, prior, last, c)
    by = {r["photo"]["sha"]: r for r in load(base/"inputs/rows.json") if r["part"] != "hand"}
    for f in ("question", "track", "keep", "linked"):
        d[f] = np.zeros(len(c["ids"]), bool)
    for f in ("boxes", "order"):
        d[f] = np.zeros(len(c["ids"]), int)
    d["quality"] = np.zeros(len(c["ids"]))
    rows = []
    files = [read(lower/"data"/(k+".jsonl")) for k in ("raw", "diagnostics", "anonymous")]
    for n, (i, raw, diag, views) in enumerate(zip(d["ids"], *files, strict=True)):
        item = by.pop(raw["sha"])
        size, part = item["photo"]["size"], item["part"]
        p = raw["joints"]
        require(i == item["i"] and part == c["part"][n] and c["sha"][n] == raw["sha"]
                and raw["i"] == n and not diag["subject_verified"]
                and raw["boxes"][0] == [0, 0, *size] and c["h"][n] == item["h"], "binding")
        if not d["gap"][n]:
            continue
        before = centers(p[0], size, part)
        require(sum(map(bool, before)) == c["visible"][n] and
                int(bool(before[1]))-int(bool(before[0])) == c["side"][n], "original")
        d["boxes"][n] = len(p)-1
        j, _ = unique([None]+[link(p[0], v, size) for v in p[1:]], diag["people"])
        d["linked"][n] = j is not None
        q = diag["selection"]["question"]["index"]
        xy, h = candidate(p, q, size, part)
        tx, g = candidate(p, j, size, part)
        np.testing.assert_array_equal(xy, views["question"]["middle"])
        require(h == c["g"][n] and (not (h and g) or (q == j and xy == tx and g == h)), "union")
        if not (g or h):
            continue
        d["question"][n], d["track"][n] = bool(h), bool(g)
        d["order"][n] = h or g
        pose = p[q if h else j]
        d["quality"][n] = old.strength(pose, size, part).min()
        d["keep"][n] = retained(before, centers(pose, size, part), size)
        if not h:
            row = dict(i=int(i), part=part, xy=tx, question=item["question"], photo=item["photo"])
            row["stamps"] = stamp(render(row))
            rows.append(row)
    q, t = d["question"], d["track"]
    require(not by and (sum(d["gap"]), sum(q), sum(t), sum(q & t), len(rows)) ==
            (118, 36, 23, 16, 7), "census")
    routes = filters(d)
    for k, v in routes.items():
        d["use_"+k] = v
    def stats(s):
        masks = dict(linked=d["linked"], both=q & t, union=q | t, new=t & ~q,
                     new_kept=routes["A"] & ~q, old_kept=q & d["keep"], **routes)
        return dict(n=int(s.sum()), groups=len(set(d["group"][s])), boxes=int(sum(d["boxes"][s])),
                    **{k: int(sum(v & s)) for k, v in masks.items()})
    coverage = {k: stats(d["gap"] & m) for k, m in dict(all=d["gap"], foot=d["part"] == "foot",
                leg=d["part"] == "leg", none=d["visible"] == 0, one=d["visible"] == 1,
                close=d["visible"] == 2).items()}
    coverage["strata"] = {k: stats(np.isin(np.arange(len(q)), ix)) for k, ix in strata(d, q | t)}
    out.mkdir()
    dump(out/"views.json", rows)
    dump(out/"coverage.json", coverage)
    np.savez(out/"history.npz", **d)
    dump(out/"seal.json", dict(code=digest(Path(__file__)), protocol=digest(PLAN),
         files={p.name: digest(p) for p in out.iterdir()}))
    print(coverage["all"], digest(out/"seal.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in "lower cross banks rec depth prior last base out".split():
        parser.add_argument(arg, type=Path)
    prepare(*vars(parser.parse_args()).values())
