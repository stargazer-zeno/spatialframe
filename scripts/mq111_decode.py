"""Verify rendered inputs, repeat and historical margins, then seal all rules.

python -B scripts/mq111_decode.py MQ84_DATA MQ84_CAPTURE RUN PAIR_PIN Q4_PIN Q8_PIN OUT
"""
import argparse
from pathlib import Path

import numpy as np

from mq8_data import digest, dump, read
from mq77_inputs import seal, load, MODELS
from mq77_policy import order, require
import mq111_capture as cap

LEGACY = dict(q4="0f840a61c9d76a106f1b99ca02fb267cd229745c01978bdd6b23902927c8f0fc",
              q8="36b01e5ebbf1e41c198d8e144f44fb43d6e3197e532f2349f4b3901fffcfd5b8")


def decision(x, fallback=0):
    require(np.isfinite(x), "nonfinite")
    return int(np.sign(x)) if abs(x) > 1e-12 else fallback


def rules(b, t, c):
    base = decision(b)
    return dict(B=base, **{k: decision(v, base) for k, v in dict(
        contrast=b+c-t, diff=c-t, target_only=2*b-t, sham=2*b-c, reverse=b+t-c,
        masked=t, control=c).items()})


def margin(x, h):
    require(h in (-1, 1), "anatomy")
    return float(order(np.array([x], float)).mean())*h


def run(data, history, root, paired_pin, q4, q8, out):
    table = {r["i"]: r for r in load(root/"paired/paired.json")}
    results, pins, records, reference = {}, dict(q4=q4, q8=q8), {}, {}
    for key in MODELS:
        seal(history/key, LEGACY[key])
        reference[key] = {r["i"]+112: r["arms"]["N"]["scores"]
                          for r in read(history/key/"scores.jsonl") if r["panel"] == "transfer"}
        folder = root/(key+"_raw")
        info = seal(folder, pins[key])
        require(info["key"] == key and info["paired"] == paired_pin and info["data"] == cap.DATA and
                info["trial"] == digest(cap.TRIAL) and info["code"] == digest(Path(cap.__file__)), "capture")
        records[key] = read(folder/"scores.jsonl")
        require(len(records[key]) == 76 and records[key][0]["values"]["B"]["scores"] ==
                load(folder/"repeat.json")["scores"], "raw repeat")
        results[key] = dict(stats=info["stats"], drift=0., changes=0, rows=[],
                            seconds=dict.fromkeys(cap.ARMS, 0.), tokens=dict.fromkeys(cap.ARMS, 0))
    for i, (idx, view) in enumerate(cap.inputs(data, root/"paired", paired_pin)):
        row = table[idx]
        for key in MODELS:
            rec, result = records[key][i], results[key]
            require(rec["i"] == idx and "".join(rec["values"]) == cap.rotate(i), "order")
            margins = {}
            for a, v in rec["values"].items():
                require(v["stamps"] == cap.stamp(view[a]) and v["seconds"] > 0, "RGB/text mismatch")
                margins[a] = margin(v["scores"], row["h"])
                result["seconds"][a] += v["seconds"]
                result["tokens"][a] += sum(v["tokens"])
            b, t, c = (margins[a] for a in cap.ARMS)
            prior = margin(reference[key][idx], row["h"])
            result["drift"] = max(result["drift"], abs(b-prior))
            result["changes"] += int(decision(prior) != decision(b))
            result["rows"].append(dict(i=idx, margins=margins, votes=rules(b, t, c)))
    out.mkdir()
    for key, v in results.items():
        require(len(v["rows"]) == 76 and len(set(v["tokens"].values())) == 1, "count")
        dump(out/(key+".json"), v)
        print(key, v["changes"], v["drift"], v["stats"], v["tokens"])
    dump(out/"seal.json", dict(raw=pins, inputs=paired_pin, legacy=LEGACY, trial=digest(cap.TRIAL),
         code=digest(Path(__file__)), files={p.name: digest(p) for p in out.iterdir()}))
    print(digest(out/"seal.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in "data history root paired_pin q4 q8 out".split():
        parser.add_argument(name, type=str if name in ("paired_pin", "q4", "q8") else Path)
    run(*vars(parser.parse_args()).values())
