"""Replay only the saved MQ76 training proposals, always holding the hand boxes fixed.

python -B scripts/mq89_replay.py MQ88 EXTRACT MQ76 MQ22_TRAIN NEW
Writes private observations and a public aggregate, without any model calls.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np

from mq8_data import digest, dump
from mq8_visor import center
from mq22_contact import verify
from mq75_data import SOURCE, require
from mq76_score import check_inputs
from mq76_geometry import describe
import mq89_geometry as geo
from mq89_extract import PLAN
from mq89_score import reference
from mq89_stats import answers, compare, doubles, questions

HIST = "5e9afb26285b3b5769b963c5625bff13a68a91ddad04dd10c20aaf94ab14fb5c"
DESIGN = ("SB", "SR", "SC", "SV", "RB", "CR", "VC", "HS", "HB", "PB", "IS", "US")


def automatic_gates(all_queries, dual, empty):
    checks = {}
    for k in "BRCV":
        q = all_queries["changes"]["S-"+k]
        checks["S-"+k] = dict(net=q["net"] > 0, no_reversal=q["omit"][0] >= 0,
                              paired=dual["changes"]["S-"+k]["net"] >= 0, present=empty == 0)
    return checks


def summarize(rows, pred, ordered, missing):
    groups = {i for i, _ in ordered}
    paired = sorted(i for i in groups if len(rows[i]["gold"]) == 2)
    singles = sorted(groups-set(paired))
    require(len(paired) == 15 and len(singles) == 12 and len(ordered) == 42, "scope")
    def measure(g):
        return compare(rows, pred, g, DESIGN)
    query = measure(questions(sorted(groups), rows))
    double = measure(doubles(paired))
    flags = automatic_gates(query, double, missing["S"])
    counts = Counter()
    cases = Counter()
    for i, j in ordered:
        d, gold = pred[i, j], rows[i]["gold"][j]
        key = ("both" if d["B"] == gold else "fix") if d["S"] == gold else (
            "harm" if d["B"] == gold else "neither")
        counts[key] += 1
        if d["S"] != gold:
            cases["".join(str(int(d[k] == gold)) for k in "HIU")] += 1
    return dict(plan=PLAN, source=HIST, missing=dict(missing), queries=query, doubles=double,
                singles=measure(questions(singles, rows)), paired_queries=measure(questions(paired, rows)),
                transitions=dict(counts), S_errors_HIU=dict(cases),
                flags=flags, evidence=all(all(f.values()) for f in flags.values()))


def run(previous, data, pilot, source, out):
    import cv2
    cv2.setNumThreads(1)
    rows, _, _, obs, human = reference(previous, data)
    require(digest(source/"seal.json") == SOURCE, "source")
    earlier = [r for r in verify(source)[0] if r.get("targets")]
    old = pilot/"results"
    require(digest(old/"seal.json") == HIST, "historical score")
    seal = json.loads((old/"seal.json").read_bytes())
    cap = Path((pilot/"capture2.path").read_text().strip())
    require(digest(old/"rows.npz") == seal["rows"] and digest(cap/"seal.json") == seal["capture"]
            and digest(pilot/"in/reference.json") == seal["reference"], "capture input")
    prompts, bank, frame, slot, truth, *_ = check_inputs(pilot/"in", cap)
    key = {(r["file"], j): (i, j) for i, r in enumerate(rows) if r["local"]
           for j in range(len(r["gold"]))}
    require(len(key) == 42, "local inputs")
    pred, ordered, observations = {}, [], []
    missing = Counter({k: 0 for k in geo.AUTO})
    kernel = geo.dilation()
    with np.load(old/"rows.npz", allow_pickle=False) as history:
        for name, values in (("frame", frame), ("slot", slot), ("truth", truth)):
            require(np.array_equal(history[name], values), "archive order")
        for n, prompt in enumerate(prompts):
            i, j = key.pop((prompt["file"], int(slot[n])))
            r, old_row = rows[i], earlier[int(frame[n])]
            require(old_row["video"] == r["video"] and old_row["image"] == r["image"]
                    and old_row["targets"][j] == r["targets"][j] and truth[n] == r["gold"][j],
                    "location or contact join")
            require([center(b) for b in prompt["boxes"]] == r["hands"]+[r["targets"][j]["point"]],
                    "fixed centers")
            hands = bank["B"][n, :2].astype(np.uint8)
            h, s = (bank[k][n, 2].astype(np.uint8) for k in ("H", "S"))
            components, masks = geo.predicted(s, h)
            known = geo.measure(hands, (bank["B"][n, 2].astype(np.uint8), h), kernel)
            ref = obs[i][j]
            require(known["values"] == [ref["values"][k] for k in (0, -1)]
                    and known["den"] == ref["den"], "annotation reconstruction")
            auto = geo.measure(hands, masks, kernel)
            auto.update(fallback=ref["fallback"], components=components)
            d = answers(auto, geo.AUTO)
            for k, m in zip(geo.AUTO, masks, strict=True):
                mixed = np.stack([*hands, m]).astype(bool)
                _, forced, _, empty = describe(mixed, prompt["boxes"])
                require(d[k] == forced, "distance replay")
                missing[k] += int(empty)
            require(human[i, j]["B"] == history["pred_BB"][n], "old full box")
            pred[i, j] = dict(d, **{k: human[i, j][k] for k in "BPH"})
            ordered.append((i, j))
            observations.append(dict(index=[i, j], measurements=auto, decisions=pred[i, j]))
    require(not key and len(pred) == len(ordered), "unmatched inputs")
    summary = summarize(rows, pred, ordered, missing)
    out.mkdir()
    dump(out/"observations.json", observations)
    dump(out/"replay.json", summary)
    print((out/"replay.json").resolve(), digest(out/"replay.json"))
    for k in ("queries", "doubles", "singles", "paired_queries"):
        print(k, summary[k]["n"], summary[k]["hits"])
    print(summary["flags"], summary["evidence"], summary["transitions"], summary["S_errors_HIU"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("paths", nargs=5, type=Path)
    run(*cli.parse_args().paths)
