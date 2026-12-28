"""Offline archive adapter for MQ122. Extract only requested model margins.

python -B scripts/mq122_pack.py SELECTED PIN MQ16 MQ49 MQ69 MQ91 MQ105 NEW
The private packet is the only response source for the separate replay process.
"""
import argparse
from pathlib import Path

import numpy as np
from mq8_data import digest, dump, read
from mq30_data import plan
from mq61_score import array
from mq77_inputs import load, seal, MODELS
from mq77_policy import require
from mq91_decode import margins
from mq101_audit import PINS, reorder
from mq105_prepare import SOURCES
from mq116_inputs import PINS as PROBE
from mq122_policy import PAID


def build(folder, pin, source, color, body, base, probe, out):
    seal(folder, pin)
    rows = load(folder/"rows.json")
    public = plan(source)[0]
    ids = [r["i"] for r in rows]
    seal(color/"blind", SOURCES["qwen"])
    seal(body/"data", PINS["body"])
    seal(base/"inputs", SOURCES["index"])
    root = Path((base/"train.path").read_text().strip())/"data"
    seal(root, PROBE["capture"])
    seal(probe/"inputs", PROBE["inputs"])
    require(seal(probe/"raw", PROBE["raw"])["inputs"] == PROBE["inputs"], "capture")
    np.testing.assert_array_equal(ids, array(body/"data/meta.npz")["ids"])
    q = [array(body/"data"/(k+"_mirror.npz")) for k in MODELS]
    alt = [array(color/"blind"/("question_"+k+".npz")) for k in MODELS]
    lower = [r["i"] for r in rows if r["part"] != "hand"]
    for a in alt:
        np.testing.assert_array_equal(lower, a["index"])
    history = reorder(load(base/"inputs/rows.json"), ids)
    pairs = reorder(load(probe/"inputs/rows.json"), ids)
    raw = reorder(read(root/"raw.jsonl"), ids)
    other = load(probe/"raw/logits.json")
    bank = {v["i"]: v for v in other}
    require(len(bank) == len(other), "duplicate")
    paid = []
    for n, r in enumerate(rows):
        kind, i = r["kind"], r["i"]
        if kind not in PAID:
            continue
        new = kind == "restored"
        direct = kind == "direct"
        meta = pairs[n] if new else history[n]
        require(meta["part"] == r["part"] and meta["photo"]["sha"] == r["sha"] == public[i]["sha"]
                and all(meta[k] == public[i][k] for k in ("options", "question"))
                and meta["h"] == r["h"], "request binding")
        if not direct:
            prefix = "alt_" if new else ""
            require(meta[prefix+"xy"] == r["xy"] and meta[prefix+"h"] == r["order"], "markers")
        if new:
            j = lower.index(i)
            require(all(a["h"][j] == r["order"] for a in alt), "recovery order")
            x = [a["u"][j] for a in alt]
            cap = bank[i]
            require(cap["arms"] == ["restore"] and len(cap["tokens"]) == 2, "restored only")
            loc = [0, 1]
        else:
            require(all(a["h"][n] == r["h"] for a in q), "original order")
            x = [a["direct" if direct else "screen"][n] for a in q]
            cap = raw[n]
            key = "D" if direct else "EQ"
            loc = [j for j, k in enumerate(cap["keys"]) if k == key]
            require(len(loc) == 2 and loc[1] == loc[0]+1, "same arm")
        x.append(margins([cap["logits"][j] for j in loc], direct))
        paid.append(dict(i=i, kind=kind, margins=np.asarray(x).tolist(), tiles=cap["tiles"],
                         tokens=[cap["tokens"][j] for j in loc]))
    out.mkdir()
    dump(out/"paid.json", paid)
    dump(out/"seal.json", dict(selected=pin, code=digest(Path(__file__)),
                              files={"paid.json": digest(out/"paid.json")}))
    print(len(paid), digest(out/"seal.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("selected", type=Path)
    p.add_argument("pin")
    p.add_argument("paths", nargs=6, type=Path)
    a = p.parse_args()
    build(a.selected, a.pin, *a.paths)
