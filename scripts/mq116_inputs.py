"""Align frozen MQ91, MQ105 and MQ115, output private predictions and rendering rows.

python -B scripts/mq116_inputs.py MQ33 MQ91 MQ101 MQ105 MQ115 MQ80 MQ93 NEW
"""
import argparse
from pathlib import Path

import numpy as np

from mq8_data import digest, dump, read
from mq61_score import array
from mq77_inputs import load, seal, MODELS
from mq77_policy import require
from mq80_score import FROZEN
from mq91_decode import decisions
from mq93_fit import design
from mq105_prepare import SOURCES, choices, versions
from mq105_score import decode
from mq115_score import frozen

PLAN = Path(__file__).resolve().parents[1]/"reports/mq116_transfer/protocol.md"
PINS = dict(inputs="2ba1cdbcd8f9d485bdd6f83e3896a0841e10a18887bf3f572553b8cbde464180",
            raw="7f6d7670ea607f668901ecc12e16b902cab6fc70571eddab68a17e4b99efeb68",
            blind="ae408b24d51f9ffb32a83b71e76367778e266cdad2bb2c9d5c5dd6a0ec28999f",
            capture="0379138a4ebc82c2a216f6b54e350df794f41f009017246285d3e1252ed3836a")
ARMS = ("K", "S", "V", "P", "Q")
same = np.testing.assert_array_equal


def overlays(base, rule, depth, gap):
    require(not np.any((rule != 0) & (depth != 0)) and not np.any(gap & ((rule != 0) | (depth != 0))),
            "overlapping support")
    m = np.where(rule, rule, base)
    return m, np.where(depth, depth, m)


def history(lower, base, index, probe, previous, depth, prior):
    seal(lower/"data", SOURCES["lower"])
    seal(base/"inputs", SOURCES["index"])
    require(seal(base/"decode", SOURCES["decode"])["capture"] == PINS["capture"], "capture")
    path = Path((base/"train.path").read_text().strip())/"data"
    seal(path, PINS["capture"])
    seal(index/"blind", SOURCES["body"])
    require(seal(probe/"inputs", PINS["inputs"])["version"] == versions(), "index")
    require(seal(probe/"raw", PINS["raw"])["inputs"] == PINS["inputs"], "restore")
    seal(depth/"freeze", FROZEN)
    d = frozen(previous/"blind", PINS["blind"])
    b, hist = design(prior/"input"), array(index/"blind/body.npz")
    take = b["part"] != "hand"
    for k in ("ids", "group", "part"):
        same(d[k], b[k][take])
        same(d[k], hist[k][take])
    same(b["h"], hist["h"])
    same(d["gap"], b["h"][take] == 0)
    same(d["question"], d["use_Q"])
    rows, raw = load(probe/"inputs/rows.json"), load(probe/"raw/logits.json")
    a = decode(rows, raw)
    same(a["E"], hist["intern_E"])
    bank = {r["i"]: r for r in raw}
    old = {r["i"]: r for r in rows}
    orig, frozen91 = load(base/"inputs/rows.json"), load(base/"decode/decisions.json")
    records = read(path/"raw.jsonl")
    orig, frozen91, records = [{r["i"]: r for r in src} for src in (orig, frozen91, records)]
    require(len(orig) == 609 and set(orig) == set(records) == set(frozen91) == set(old), "source IDs")
    same([r["i"] for r in rows], hist["ids"])
    diag = [read(lower/"data"/(key+".jsonl")) for key in ("raw", "diagnostics", "anonymous")]
    by_image = {v["sha"]: (t, anon) for v, t, anon in zip(*diag, strict=True)}
    jobs, pred, tokens, tiles = [], [], [], []
    for j, i in enumerate(d["ids"]):
        r, ref, p, v = old[i], orig[i], frozen91[i], records[i]
        require(all(r[k] == ref[k] for k in ("i", "part", "photo", "question", "options", "h", "xy"))
                and decisions(ref, v) == p, "changed MQ91 row")
        reason, xy, left = choices(False, *by_image[r["photo"]["sha"]])
        h = 1-2*left if xy else 0
        require((reason, xy, h) == (r["reason"], r["alt_xy"], r["alt_h"]) and
                bool(h and not r["h"]) == r["recovered"] == d["question"][j], "MQ33 pair")
        if r["recovered"]:
            require(h == d["order"][j] and bank[i]["tiles"] == v["tiles"], "screen order")
            for k in MODELS:
                require(r["qwen"][k] == d[k+"_Q"][j], "anonymous replay")
            jobs.append({k: r[k] for k in ("i", "part", "photo", "question", "options", "h",
                                           "alt_h", "alt_xy", "recovered")})
        pred.append([p["pred"][k] for k in ("D", "LQ", "EQ", "NQ")])
        tokens.append([sum(p["costs"].get(k, p["costs"]["D"])) for k in ("D", "LQ", "EQ", "NQ")])
        tiles.append(v["tiles"])
    data = {k: d[k] for k in ("ids", "part", "group", "gap", "question", "side", "order")}
    for key, votes, cost in zip("DLEN", np.transpose(pred), np.transpose(tokens), strict=True):
        if key != "N":
            same(votes, hist["intern_"+key][take])
        data[key], data["cost_"+key] = votes, cost
    z = array(depth/"freeze/cues.npz")
    change = np.zeros(len(take), int)
    change[z["ix"]] = z["C"]*z["mult"]
    rule, change = (b["h"]*b["rule"])[take].astype(int), change[take]
    require((np.count_nonzero(rule), np.count_nonzero(change)) == (136, 64), "fixed votes")
    data["M"], data["K"] = overlays(data["E"], rule, change, d["gap"])
    for key in MODELS:
        m, k = overlays(d[key+"F"], rule, change, d["gap"])
        same(m, d[key+"M"])
        same(k, d[key+"_K"])
        for arm in ARMS:
            data[key+"_"+arm] = d[key+"_"+arm]
        data[key+"more"] = d[key+"more"]
    data.update(tiles=np.array(tiles), restore=a["restore"][take], cost_restore=a["recovery_cost"][take],
                archived=np.array([bank[r["i"]]["logits"] for r in jobs]), rule=rule, depth=change)
    return data, jobs


def main(lower, base, index, probe, previous, depth, prior, out):
    data, jobs = history(lower, base, index, probe, previous, depth, prior)
    gap, q, single = data["gap"], data["question"], data["side"] != 0
    coverage = dict(rows=len(gap), groups=len(set(data["group"])), gaps=int(sum(gap)),
                    single=int(sum(single)), restored=len(jobs), extra=int(sum(q & ~single)),
                    overlap=int(sum(q & single)), residual=int(sum(gap & ~q & ~single)))
    require(list(coverage.values()) == [369, 285, 118, 44, 36, 23, 13, 51] and
            not np.any((single | q) & ~gap), "population")
    out.mkdir()
    dump(out/"coverage.json", coverage)
    dump(out/"views.json", jobs)
    np.savez(out/"history.npz", **data)
    dump(out/"seal.json", dict(code=digest(Path(__file__)), protocol=digest(PLAN), sources=PINS,
                               files={p.name: digest(p) for p in out.iterdir()}))
    print(coverage, digest(out/"seal.json"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("paths", nargs=8, type=Path)
    main(*cli.parse_args().paths)
