"""Verify MQ85 captures and seal all agent decisions, no train answers.

python -B scripts/mq85_decode.py MQ8 MQ83 MQ84 CAPTURE NEW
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
from mq84_views import PANELS
from mq85_capture import binding
from mq85_views import ARMS, SIZES, PILOT, history, render, rotation
from mq85_policy import combine, deploy
import mq85_policy


def score_rows(rows, records, indices, old, expected):
    require(len(indices) == len(records), "incomplete")
    matrices = {a: [] for a in ARMS}
    time = dict.fromkeys(ARMS, 0.)
    tokens = dict.fromkeys(ARMS, 0)
    alpha = []
    for i, result in zip(indices, records):
        row = rows[i]
        require((i, row["panel"], row["i"]) == (result["index"], result["panel"], result["i"])
                and tuple(result["arms"]) == rotation(i), "order")
        stamps, slot = expected[i]
        require(result["prompts"] == stamps and result["alpha"] == slot, "replay key")
        alpha.append(slot)
        for name, v in result["arms"].items():
            z = np.asarray(v["scores"], float)
            l, r = v["tokens"]
            require(l == r > 0 and v["free"] >= RESERVE and v["seconds"] > 0 and
                    z.shape == (2, 10) and np.isfinite(z).all(), "capture")
            require(v["tokens"] == old[i]["arms"]["N"]["tokens"], "control tokens")
            matrices[name].append(z)
            time[name] += v["seconds"]
            tokens[name] += l+r
        np.testing.assert_array_equal(result["arms"]["N"]["scores"], old[i]["arms"]["N"]["scores"])
    return {k: order(v) for k, v in matrices.items()}, np.array(alpha), dict(seconds=time, tokens=tokens)


def decode(meta, previous, z, alpha, prior):
    idx = np.flatnonzero(meta["state"] == 3)
    h = meta["hand"][idx]
    np.testing.assert_array_equal(idx, previous["rows"])
    np.testing.assert_array_equal(h, previous["h"])
    means = combine(z["N"], z["R"], z["U"], z["V"], alpha)
    for key in ("L", "E", "X"):
        means[key] = order([r["arms"][key]["scores"] for r in prior]).mean(1)
    means["P"] = (means["E"]+means["X"])/2
    result = deploy(meta["state"], h, previous["direct"], means)
    for k in ("N", "L", "E", "X"):
        np.testing.assert_array_equal(result[k], previous[k])
    return dict(result, direct=previous["direct"], alpha=alpha, rows=idx, h=h,
                grid=sign(np.column_stack((z["N"], z["R"]))))


def run(bank, prev, prior, cap, out):
    seal(prev/"blind", BLIND)
    require((cap/"worker.exit").read_text().strip() == "0", "worker")
    data = prior/"data"
    initial = binding(data)
    rows = load(data/"views.json")
    require(len(rows) == 4+sum(SIZES), "rows")
    expected = [render(r)[1:] for r in rows]
    out.mkdir()
    info = {}
    for key in MODELS:
        root = cap/key
        pin = digest(root/"seal.json")
        meta = seal(root, pin)
        require(set(meta["files"]) == {"config.json", "scores.jsonl", "pilot.jsonl"}
                and meta["inputs"] == 2496 and meta["preflight"] == 64, "files")
        cfg = load(root/"config.json")
        old = settings(bank, key)
        require(cfg["key"] == key and cfg["initial"] == initial and cfg["batch_size"] == 2
                and cfg["cap"] == CAP[key] and all(cfg[k] == old[k] for k in
                    ("model", "revision", "seed", "ids", "pixels", "torch", "python",
                     "transformers", "cuda", "attention", "dtype")), "configuration")
        info[key] = dict(seal=pin, model=cfg["model"], revision=cfg["revision"], seed=cfg["seed"],
                         peak_mib=meta["peak_bytes"]/2**20, main_seconds=meta["seconds"],
                         total_seconds=meta["total_seconds"], panels={})
        ref = history(prior, key)
        pilot, _, cost = score_rows(rows, read(root/"pilot.jsonl"), PILOT, ref, expected)
        info[key]["pilot"] = cost
        records = read(root/"scores.jsonl")
        require(len(records) == sum(SIZES), "records")
        for j, i in enumerate(PILOT):
            if i >= 4:
                for k in ARMS:
                    z = order([records[i-4]["arms"][k]["scores"]])
                    np.testing.assert_array_equal(pilot[k][j], z[0])
        j = 0
        for name, n in zip(PANELS, SIZES):
            sl = slice(j+4, j+4+n)
            base = array(prev/f"blind/{name}.npz")
            prev_key = array(prior/f"blind/{name}_{key}.npz")
            indices = np.flatnonzero(base["state"] == 3)
            require(len(indices) == n and all(r["panel"] == name and r["i"] == i
                    and r["h"] == base["hand"][i] for r, i in zip(rows[sl], indices)), "cohort")
            z, alpha, cost = score_rows(rows, records[j:j+n], range(sl.start, sl.stop), ref, expected)
            result = decode(base, prev_key, z, alpha, ref[sl])
            np.savez(out/f"{name}_{key}.npz", **result)
            two = 2*int(sum(abs(base["state"]) != 1))
            info[key]["panels"][name] = dict(cost, pairs=n, two=two, four=two+2*n,
                                            direct_calls=2*len(base["state"]))
            print(key, name, info[key]["panels"][name])
            j += n
    dump(out/"cost.json", info)
    dump(out/"seal.json", dict(**initial, decoder=digest(Path(__file__)),
                               policy=digest(Path(mq85_policy.__file__)),
                               files={f.name: digest(f) for f in out.iterdir()}))
    print("sealed", digest(out/"seal.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs=5)
    run(*parser.parse_args().paths)
