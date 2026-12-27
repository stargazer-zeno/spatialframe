"""Seal MQ84 predictions before pairing with training answers.

python -B scripts/mq84_decode.py MQ8 MQ83 DATA CAPTURE NEW
"""
import argparse
from pathlib import Path

import numpy as np
from mq8_data import digest, dump, read
from mq34_views import settings
from mq53_vision import CAP, RESERVE
from mq61_score import array
from mq77_inputs import MODELS, seal, load
from mq77_policy import require, order, sign
from mq83_score import BLIND
from mq84_capture import binding
from mq84_views import ARMS, PANELS, SIZES, rotation


def score_rows(rows, records, start):
    require(len(rows) == len(records), "incomplete")
    matrices = {a: [] for a in ARMS}
    time = dict.fromkeys(ARMS, 0.)
    tokens = dict.fromkeys(ARMS, 0)
    for i, (row, result) in enumerate(zip(rows, records), start):
        require((i, row["panel"], row["i"]) == (result["index"], result["panel"], result["i"])
                and tuple(result["arms"]) == rotation(i), "row order")
        lengths = {}
        for name, v in result["arms"].items():
            z = np.asarray(v["scores"], float)
            l, r = v["tokens"]
            require(l == r > 0 and v["free"] >= RESERVE and v["seconds"] > 0 and
                    z.shape == (2, 10) and np.isfinite(z).all(), "capture")
            matrices[name].append(z)
            lengths[name] = l
            time[name] += v["seconds"]
            tokens[name] += l+r
        require(lengths["E"] == lengths["X"] == lengths["N"] > lengths["L"], "tokens")
    return {k: np.array(v) for k, v in matrices.items()}, dict(seconds=time, tokens=tokens)


def decode(meta, previous, measured, prior):
    idx = np.flatnonzero(meta["state"] == 3)
    h = meta["hand"][idx]
    require(np.isin(h, (-1, 1)).all() and prior.shape == (len(idx), 2, 10), "side")
    np.testing.assert_array_equal(sign(order(prior).mean(1)), previous["action"][idx])
    result = dict(rows=idx, h=h, direct=previous["direct"], old=previous["hand"])
    for k in ARMS:
        margins = order(measured[k])
        action = sign(margins.mean(1))
        y = previous["hand"].copy()
        y[idx] = action*h
        result[k], result[k+"_views"] = y, sign(margins)
    drift = order(measured["L"]).mean(1) - order(prior).mean(1)
    return result, dict(max_abs_delta=float(abs(drift).max()),
                        mean_abs_delta=float(abs(drift).mean()),
                        changed_margins=int(np.count_nonzero(abs(drift) > 1e-12)),
                        changed_vectors=int(np.any(prior != measured["L"], axis=2).sum()),
                        changed_answers=int(sum(result["old"] != result["L"])))


def run(bank, prev, data, cap, out):
    seal(prev/"blind", BLIND)
    require((cap/"worker.exit").read_text().strip() == "0", "worker")
    initial = binding(data)
    history = array(data/"history.npz")
    pilot = load(data/"pilot.json")
    rows = load(data/"views.json")
    out.mkdir()
    info = {}
    for key in MODELS:
        root = cap/key
        pin = digest(root/"seal.json")
        meta = seal(root, pin)
        require(set(meta["files"]) == {"config.json", "scores.jsonl", "pilot.jsonl", "mirror.json"}
                and meta["inputs"] == 2496 and meta["preflight"] == 36, "files")
        cfg = load(root/"config.json")
        old = settings(bank, key)
        require(cfg["key"] == key and cfg["initial"] == initial and cfg["batch_size"] == 2
                and cfg["cap"] == CAP[key] and all(cfg[k] == old[k] for k in
                    ("model", "revision", "seed", "ids", "pixels", "torch", "python",
                     "transformers", "cuda", "attention", "dtype")), "configuration")
        info[key] = dict(seal=pin, model=cfg["model"], revision=cfg["revision"], seed=cfg["seed"],
                         peak_mib=meta["peak_bytes"]/2**20, main_seconds=meta["seconds"],
                         total_seconds=meta["total_seconds"], panels={})
        check = load(root/"mirror.json")
        np.testing.assert_array_equal(check["scores"], pilot["scores"][key])
        first, cost = score_rows(rows[:4], read(root/"pilot.jsonl"), 0)
        np.testing.assert_array_equal(first["L"], history[key][:4])
        info[key]["pilot"] = dict(cost, mirror_seconds=check["seconds"])
        records = read(root/"scores.jsonl")
        require(len(records) == sum(SIZES) == len(rows)-4, "records")
        j = 0
        for name, n in zip(PANELS, SIZES):
            sl = slice(j+4, j+4+n)
            sample = rows[sl]
            base = array(prev/f"blind/{name}.npz")
            prev_key = array(prev/f"blind/{name}_{key}.npz")
            indices = np.flatnonzero(base["state"] == 3)
            require(len(indices) == n and all(r["panel"] == name and r["i"] == i
                    and r["h"] == base["hand"][i] for r, i in zip(sample, indices)), "cohort")
            measured, cost = score_rows(sample, records[j:j+n], j+4)
            result, drift = decode(base, prev_key, measured, history[key][sl])
            np.savez(out/f"{name}_{key}.npz", **result)
            info[key]["panels"][name] = dict(cost, drift=drift, pairs=n,
                calls_per_policy=2*int(sum(abs(base["state"]) != 1)),
                direct_calls=2*len(base["state"]))
            print(key, name, info[key]["panels"][name])
            j += n
    dump(out/"cost.json", info)
    dump(out/"seal.json", dict(**initial, decoder=digest(Path(__file__)),
                               files={f.name: digest(f) for f in out.iterdir()}))
    print("sealed", digest(out/"seal.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs=5)
    run(*parser.parse_args().paths)
