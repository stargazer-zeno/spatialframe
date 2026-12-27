"""Replay and seal all MQ87 policies without access to the selected labels.

python -B scripts/mq87_decode.py MQ8 MQ84 POSE CAPTURE NEW POSE_SHA256
"""
import argparse
from pathlib import Path

import numpy as np
from mq8_data import dump, digest, read
from mq34_views import settings
from mq53_vision import RESERVE, CAP
from mq77_inputs import MODELS, load, seal
from mq77_policy import require, order, sign
from mq85_views import history
from mq87_views import ARMS, PLAN, assemble, render, rotation
from mq87_capture import binding

POLICIES = ("N", "R", "L", "E", "D", "B", "F", "J")


def decide(state, wrist, elbow, direct, positions):
    """All arrays use signs. A zero outside the dual-wrist route means not measured."""
    state, wrist, elbow, direct = map(np.asarray, (state, wrist, elbow, direct))
    pair = state == 3
    require(state.ndim == 1 and np.isin(state, [-1, 1, 0, 2, 3]).all()
            and direct.shape == state.shape and np.isin(direct, [-1, 0, 1]).all(), "side routes")
    require(set(positions) == set("NREL"), "arms")
    for x in (wrist, elbow, *positions.values()):
        require(x.shape == state.shape and np.isin(x, [-1, 0, 1]).all() and not x[~pair].any(),
                "physical candidates")
    require(np.all(wrist[pair]) and np.all(elbow[pair]), "missing mapping")
    fallback = np.where(abs(state) == 1, state, direct)
    result = dict(D=direct, B=fallback)
    for k, action in positions.items():
        result[k] = np.where(pair, action*wrist, fallback)
    result["F"] = np.where(pair, -positions["N"], fallback)
    result["J"] = np.where(pair, positions["N"]*elbow, fallback)
    return result


def decode(rows, records, stamps):
    state, wrist, elbow = (np.array([r[k] for r in rows]) for k in ("state", "h", "elbow"))
    margins = {k: np.zeros(len(rows)) for k in ARMS}
    tok = {k: np.zeros(len(rows), dtype=int) for k in ARMS}
    elapsed = {k: np.zeros(len(rows)) for k in ARMS}
    for i, (rec, expected) in enumerate(zip(records, stamps, strict=True)):
        require(rec["i"] == i and rec["stamps"] == expected and
                tuple(rec["arms"]) == rotation(i, state[i] == 3), "blind response")
        for k, v in rec["arms"].items():
            m = order([v["scores"]], choice=k == "D")
            margins[k][i] = m.mean()
            l, r = v["tokens"]
            require(l == r > 0 and v["seconds"] > 0 and v["free"] >= RESERVE, "resource log")
            tok[k][i] = l+r
            elapsed[k][i] = v["seconds"]
        require(tok["N"][i] == tok["E"][i] == tok["R"][i], "token lengths")
    positions = {k: sign(margins[k]) for k in "NREL"}
    decisions = decide(state, wrist, elbow, sign(margins["D"]), positions)
    costs = {}
    for k in POLICIES:
        arm = "N" if k in ("F", "J") else k
        def budget(vec):
            if arm == "D":
                return vec["D"]
            routed = vec["D"] if arm == "B" else vec[arm]
            return np.where(state == 3, routed, np.where(abs(state) == 1, 0, vec["D"]))
        lengths = budget(tok)
        costs[k] = dict(inputs=int(2*sum(lengths > 0)), tokens=int(lengths.sum()),
                        forward_seconds=float(budget(elapsed).sum()))
    require(all(costs[k]["tokens"] == costs["N"]["tokens"] for k in "ERFJ"), "cost parity")
    return dict(state=state, wrist=wrist, elbow=elbow, **decisions,
                **{"action_"+k: v for k, v in positions.items()}), costs


def run(bank, prior, pose, cap, out, pin):
    require((cap/"worker.exit").read_text().strip() == "0", "capture incomplete")
    rows = assemble(pose, pin)
    stamps = [render(row)[1] for row in rows]
    out.mkdir()
    info = {}
    for key in MODELS:
        root = cap/key
        rawpin = digest(root/"seal.json")
        log = seal(root, rawpin)
        require(set(log["files"]) == {"config.json", "scores.jsonl", "pilot.jsonl"}
                and log["inputs"] == 2*sum(map(len, stamps)) and log["preflight"] == 24, "size")
        cfg, old = load(root/"config.json"), settings(bank, key)
        require(cfg["key"] == key and cfg["initial"] == binding(pin) and cfg["batch_size"] == 2
                and cfg["cap"] == CAP[key] and all(cfg[k] == old[k] for k in
                    ("model", "revision", "seed", "ids", "pixels", "torch", "python",
                     "transformers", "cuda", "attention", "dtype")), "settings")
        reference = history(prior, key)
        pilots = read(root/"pilot.jsonl")
        require(len(pilots) == 4, "pilot")
        for i, rec in enumerate(pilots):
            require(rec["i"] == i and set(rec["arms"]) == set("NEL"), "pilot arms")
            for k, response in rec["arms"].items():
                np.testing.assert_array_equal(response["scores"], reference[i]["arms"][k]["scores"])
                require(response["tokens"] == reference[i]["arms"][k]["tokens"], "pilot tokens")
        data, cost = decode(rows, read(root/"scores.jsonl"), stamps)
        np.savez(out/f"{key}.npz", **data)
        info[key] = dict(seal=rawpin, model=cfg["model"], revision=cfg["revision"], seed=cfg["seed"],
                         peak_mib=log["peak_bytes"]/2**20, main_seconds=log["seconds"],
                         total_seconds=log["total_seconds"], inputs=log["inputs"],
                         preflight=log["preflight"], policies=cost)
        print(key, cost)
    dump(out/"cost.json", info)
    dump(out/"seal.json", dict(plan=PLAN, pose=pin, decoder=digest(Path(__file__)),
                               files={p.name: digest(p) for p in out.iterdir()}))
    print("sealed", digest(out/"seal.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("paths", nargs=5, type=Path)
    p.add_argument("pin")
    args = p.parse_args()
    run(*args.paths, args.pin)
