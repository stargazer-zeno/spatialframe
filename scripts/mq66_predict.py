"""Seal MQ66 lower-limb recovery masks and decisions before reading training labels.

python -B scripts/mq66_predict.py BASE CAP MQ65 ROOT
Recover original joint chains and both candidate orders from the pinned archive.
"""
import argparse
from pathlib import Path
import re
import numpy as np
from mq8_data import digest, dump, checked
from mq16_fit import require, load
from mq23_transfer import verify
from mq25_score import sign
from mq30_data import plan, components
from mq31_chains import endpoints, extract, select
from mq61_score import array

PINS = {"data": "d90420466fb5c461f0247530d0a3a9524ea35a446c6f3841bd478a89b7d2783c",
        "predictions": "cf58f71ef9eb58f3526c6aa56fb8f48371da7e0bccb3739cb1b75f81473e225d"}
CAP = "1ee941ebe7e70bdf69ec03261df15649704b84ecbad9d3b21137d282b648ce10"
PROTOCOL = Path(__file__).resolve().parents[1]/"reports/mq66_recover/protocol.md"
KEYS = ("q4", "q8")
ARMS = ("D", "F", "B", "BBh", "Q", "S", "P", "V", "I", "L", "R", "Z", "G", "anti", "left", "right", "coin")


def category(text):
    if re.search(r"raise|raising|lift|suspend", text, re.I):
        return "lift"
    if re.search(r"forward|in front|ahead", text, re.I):
        return "forward"
    return "other"


def strength(joints, size, part):
    def q(i):
        x, y, v = joints[i]
        return v if 0 <= x < size[0] and 0 <= y < size[1] else -1
    def weakest(i):
        if part == "leg":
            return min(q(13+i), q(15+i))
        n = 17+3*i
        return min(q(n+2), max(q(n), q(n+1)))
    return np.array([weakest(0), weakest(1)])


def inspect(joints, size, part, order):
    body = extract(joints, size, "coco133")
    start, end = endpoints(body, part)
    ready = np.array([bool(a and b) for a, b in zip(start, end)])
    conf = strength(joints, size, part)
    np.testing.assert_array_equal(ready, conf >= .5)
    choice = select(body, size, part, "middle")
    require((choice is None and order == 0) or (choice is not None and
            1-2*int(choice[0][0][0] > choice[0][1][0]) == order), "candidate ordering")
    return ready, conf


def evidence(base, cap, previous):
    public, idx, _, parts = plan(base)
    verify(cap, {"seal.json": CAP})
    for name, pin in PINS.items():
        path = previous/name
        verify(path, {"seal.json": pin})
        verify(path, load(path/"seal.json")["files"])
    c = array(previous/"data/common.npz")
    ids = c["ids"]
    np.testing.assert_array_equal(ids, np.flatnonzero(np.isin(parts, ["leg", "foot"])))
    np.testing.assert_array_equal(c["group"], components(public, idx)[ids])
    np.testing.assert_array_equal(c["part"], parts[ids])
    raw, diag = (checked(cap, s+".jsonl", "seal.json") for s in ("raw", "diagnostics"))
    side, visibility, quality, tags = [], [], [], []
    for r, (i, obs, info) in enumerate(zip(ids, raw, diag, strict=True)):
        size, part = obs["boxes"][0][2:], parts[i]
        require(obs["sha"] == c["sha"][r] == public[i]["sha"] and info["subject_verified"] is False
                and info["selection"]["frame"]["index"] == 0, "source binding")
        ready, _ = inspect(obs["joints"][0], size, part, c["h"][r])
        side.append(int(ready[1])-int(ready[0]))
        visibility.append(sum(ready))
        alt = info["selection"]["question"]["index"]
        q = 0.
        if alt is not None:
            _, conf = inspect(obs["joints"][alt], size, part, c["g"][r])
            if c["g"][r]:
                q = conf[1]-conf[0]
        else:
            require(c["g"][r] == 0, "missing subject")
        quality.append(q)
        tags.append(category(public[i]["question"]))
    return dict(**c, side=np.array(side), visible=np.array(visibility), quality=np.array(quality),
                tag=np.array(tags), coin=np.random.default_rng(20261226).choice([-1, 1], len(ids)))


def masks(c):
    gap, single = c["h"] == 0, c["side"] != 0
    recover = gap & (c["g"] != 0)
    require(not (single & ~gap).any(), "single cannot be paired")
    m = dict(all=np.ones(len(gap), bool), frame=~gap, gap=gap, recover=recover, single=single,
             both=single & recover, only_Q=recover & ~single, only_S=single & ~recover,
             union=single | recover, rest=gap & ~recover & ~single,
             neither=c["visible"] == 0, close=gap & (c["visible"] == 2))
    for part in ("foot", "leg"):
        m[part] = c["part"] == part
        for k in ("gap", "recover", "single"):
            m[k+"_"+part] = m[part] & m[k]
    for tag in ("lift", "forward", "other"):
        m[tag] = single & (c["tag"] == tag)
    return m


def predict(c, bank):
    m = masks(c)
    r, s = m["recover"], m["single"]
    direct = sign(bank["direct"].mean(1))
    f = np.where(m["frame"], sign(bank["frame"].mean(1))*c["h"], direct)
    action = sign(bank["question"].mean(1))*c["g"]
    pair = np.where(r, action, f)
    out = dict(D=direct, F=f, B=np.where(m["frame"], bank["BBh"], direct), BBh=bank["BBh"],
               Q=pair, S=np.where(s, c["side"], f), V=np.where(s, c["side"], pair))
    for k, value in dict(P=c["side"], I=-c["side"], L=-1, R=1, Z=c["coin"]).items():
        out[k] = np.where(s & ~r, value, pair)
    out["G"] = np.where(r, sign(c["quality"]), out["P"])
    for k, value in dict(anti=-c["side"], left=-1, right=1, coin=c["coin"]).items():
        out[k] = np.where(s, value, f)
    return out


def run(base, cap, previous, root):
    c = evidence(base, cap, previous)
    m = masks(c)
    require([sum(m[k]) for k in ("all", "frame", "recover", "single", "both", "union", "neither", "close")]
            == [369, 251, 36, 44, 13, 67, 53, 21], "scope")
    out = root/"predictions"
    out.mkdir()
    np.savez(out/"masks.npz", **c)
    print({k: int(v.sum()) for k, v in m.items()})
    for key in KEYS:
        pred = predict(c, array(previous/"data"/(key+"_bank.npz")))
        require(set(pred) == set(ARMS) and all(p.shape == (369,) and np.isin(p, [-1, 0, 1]).all()
                for p in pred.values()), "outputs")
        check = array(previous/"predictions"/(key+"_hash.npz"))
        for k in ("D", "F", "B", "BBh"):
            np.testing.assert_array_equal(pred[k], check[k])
        np.savez(out/(key+".npz"), **pred)
        print(key, "locked", len(pred))
    dump(out/"seal.json", dict(code=digest(Path(__file__)), protocol=digest(PROTOCOL),
         inputs=PINS, cap=CAP, files={p.name: digest(p) for p in out.iterdir()}))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("base", "cap", "previous", "root"):
        cli.add_argument(k, type=Path)
    run(**vars(cli.parse_args()))
