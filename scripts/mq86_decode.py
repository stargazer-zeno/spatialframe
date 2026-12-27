"""Verify MQ86 captures and seal all agent decisions, no train answers.

python -B scripts/mq86_decode.py MQ8 MQ83 MQ84 MQ85 CAPTURE NEW
"""
import argparse
from pathlib import Path

import numpy as np
from mq8_data import digest, dump, read
from mq34_views import settings
from mq53_vision import CAP, RESERVE
from mq61_score import array
from mq77_inputs import MODELS, seal, load
from mq77_policy import require, order
from mq83_score import BLIND
from mq84_views import PANELS
from mq86_capture import binding
from mq85_views import SIZES, PILOT, history
from mq86_views import ARMS, render, rotation
from mq86_policy import decide
import mq86_policy


HISTORY = "bd8f1d4b5e0c89612cb4f62a826e912af251ee20a7841e09ab8102e0e98c532d"


def score_rows(rows, records, indices, old, expected, pilot=False):
    require(len(indices) == len(records), "incomplete")
    matrices = {a: [] for a in ARMS}
    time = dict.fromkeys(ARMS, 0.)
    tokens = dict.fromkeys(ARMS, 0)
    geometry = {}
    for i, result in zip(indices, records):
        row = rows[i]
        require((i, row["panel"], row["i"]) == (result["index"], result["panel"], result["i"])
                and tuple(result["arms"]) == rotation(i), "order")
        stamps, geom = expected[i]
        require(result["stamps"] == stamps and result["geometry"] == geom, "pixel/text/geometry")
        for k, v in geom.items():
            geometry.setdefault(k, []).append(v)
        lengths = set()
        if pilot:
            a, b = result["replay"], old[i]["arms"]["N"]
            np.testing.assert_array_equal(a["scores"], b["scores"])
            require(a["tokens"] == b["tokens"], "pilot replay")
        else:
            require(result["replay"] is None, "extra input")
        for name, v in result["arms"].items():
            z = np.asarray(v["scores"], float)
            l, r = v["tokens"]
            require(l == r > 0 and v["free"] >= RESERVE and v["seconds"] > 0 and
                    z.shape == (2, 10) and np.isfinite(z).all(), "response")
            lengths.add(l)
            matrices[name].append(z)
            time[name] += v["seconds"]
            tokens[name] += l+r
        require(len(lengths) == 1, "control budget")
    return {k: order(v) for k, v in matrices.items()}, geometry, dict(seconds=time, tokens=tokens)


def run(bank, prev, prior, archive, cap, out):
    seal(archive/"blind", HISTORY)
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
                and meta["inputs"] == 4368 and meta["preflight"] == 128, "files")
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
        pilot, _, cost = score_rows(rows, read(root/"pilot.jsonl"), PILOT, ref, expected, True)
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
            prev_key = array(archive/f"blind/{name}_{key}.npz")
            indices = np.flatnonzero(base["state"] == 3)
            require(len(indices) == n and all(r["panel"] == name and r["i"] == i
                    and r["h"] == base["hand"][i] for r, i in zip(rows[sl], indices)), "cohort")
            z, geom, cost = score_rows(rows, records[j:j+n], range(sl.start, sl.stop), ref, expected)
            np.testing.assert_array_equal(indices, prev_key["rows"])
            h = base["hand"][indices]
            np.testing.assert_array_equal(h, prev_key["h"])
            result = decide(z, base["state"], h, prev_key["direct"])
            result.update(rows=indices, h=h, **geom)
            for k in ("N", "R", "M", "L", "direct"):
                result[k] = prev_key[k]
            np.savez(out/f"{name}_{key}.npz", **result)
            two = 2*int(sum(abs(base["state"]) != 1))
            info[key]["panels"][name] = dict(cost, pairs=n, two=two, four=two+2*n,
                                            direct_calls=2*len(base["state"]))
            print(key, name, info[key]["panels"][name])
            j += n
    dump(out/"cost.json", info)
    dump(out/"seal.json", dict(**initial, decoder=digest(Path(__file__)),
                               policy=digest(Path(mq86_policy.__file__)),
                               files={f.name: digest(f) for f in out.iterdir()}))
    print("sealed", digest(out/"seal.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs=6)
    run(*parser.parse_args().paths)
