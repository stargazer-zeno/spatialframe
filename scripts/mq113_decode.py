"""Verify all input and token records and seal before opening training answers.

python -B scripts/mq113_decode.py MQ101 RUN VIEW_PIN Q4_PIN Q8_PIN NEW
"""
import argparse
from pathlib import Path

import numpy as np

from mq8_data import digest, dump, read
from mq61_score import array
from mq77_inputs import load, seal, MODELS
from mq77_policy import order, require, sign
from mq105_prepare import SOURCES
import mq113_capture as cap


def decode(scores, h):
    require(h in (-1, 1), "side")
    values = order(np.asarray([scores], float))[0] * h
    return int(sign(values.mean())), bool(np.prod(sign(values)) == 1)


def run(history, root, view, q4, q8, out):
    seal(history/"blind", SOURCES["body"])
    body = array(history/"blind/body.npz")
    seal(root/"views", view)
    rows = load(root/"views/views.json")
    lookup = {int(i): j for j, i in enumerate(body["ids"]) if body["part"][j] in ("foot", "leg")}
    idx = [lookup[r["i"]] for r in rows]
    require(len(set(idx)) == len(idx) == len(lookup) == 369, "cohort")
    result = {"ids": body["ids"][idx]}
    for k in ("part", "group", "h"):
        result[k] = body[k][idx]
        np.testing.assert_array_equal(result[k], [r[k] for r in rows])
    marked = result["h"] != 0
    live = [r for r in rows if r["h"]]
    for k in ("long", "ambiguous", "multi", "clipE", "clipO"):
        result[k] = np.array([r.get(k, False) for r in rows])
    pins = dict(q4=q4, q8=q8)
    for key in MODELS:
        path = root/(key+"_raw")
        info = seal(path, pins[key])
        cfg = load(path/"config.json")
        require(info["key"] == cfg["key"] == key and info["views"] == view
                and info["plan"] == digest(cap.design.PLAN)
                and info["code"] == digest(Path(cap.__file__)) and cfg["batch"] == 2, "capture")
        raw = read(path/"scores.jsonl")
        replay = load(path/"repeat.json")
        for field in ("stamps", "scores", "tokens"):
            require(raw[0]["values"]["F"][field] == replay[field], "repeat")
        for k in "DL":
            result[key+k] = body[key+"_"+k][idx]
        require(np.array_equal(result[key+"D"][~marked], result[key+"L"][~marked]), "fallback")
        for k in cap.ARMS:
            result[key+k] = result[key+"D"].copy()
            result[key+k+"_agree"] = np.zeros(len(idx), bool)
        for t, (j, r, entry) in enumerate(zip(np.flatnonzero(marked), live, raw, strict=True)):
            v = entry["values"]
            require(entry["i"] == r["i"] and "".join(v) == cap.rotate(t), "order")
            require(len({tuple(x["tokens"]) for x in v.values()}) == 1, "token budget")
            for k, item in v.items():
                require(item["stamps"] == r["stamps"][k], "input")
                pred, consistent = decode(item["scores"], r["h"])
                result[key+k][j] = pred
                result[key+k+"_agree"][j] = consistent
        print(key, "fresh vs historical changes", int(sum(result[key+"F"] != result[key+"L"])))
    out.mkdir()
    path = out/"predictions.npz"
    np.savez(path, **result)
    dump(out/"seal.json", dict(code=digest(Path(__file__)), plan=digest(cap.design.PLAN),
                              views=view, raw=pins, files={path.name: digest(path)}))
    print(digest(out/"seal.json"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in "history root view q4 q8 out".split():
        cli.add_argument(name, type=str if name in ("view", "q4", "q8") else Path)
    run(*vars(cli.parse_args()).values())
