"""Recount MQ116 from archived inputs, raw prompt logits and scoped training answers.

python -B scripts/mq116_audit.py MQ16 RUN RESULTS_SHA NEW_JSON
The recount does not use the decoder's routes, predictions or cost helpers.
"""
import argparse
from pathlib import Path

import numpy as np

from mq8_data import digest, dump
from mq61_score import array
from mq77_inputs import load, seal
from mq77_policy import require
from mq111_audit import score
from mq113_score import truth


def reconstruct(d, raw):
    out, cost = {}, {}
    bank = {r["i"]: r["scores"] for r in raw}
    actions = {"K": "", "S": "s", "Q": "q", "P": "qs", "V": "sq"}
    for arm, order in actions.items():
        for suffix in (("", "_L", "_N") if raw and "q" in order else ("",)):
            name = arm+suffix
            out[name], inputs, encoded, tiles, tokens = [], 0, 0, 0, 0
            for j, i in enumerate(d["ids"]):
                action = next((a for a in order if (d["side"][j] if a == "s" else d["question"][j])), "")
                if action == "s":
                    out[name].append(d["side"][j])
                    continue
                n = int(d["tiles"][j])
                inputs += 2
                tiles += 2*n
                if action == "q":
                    encoded += 2*n
                    if raw:
                        v = bank[i][suffix[-1] if suffix else "E"]
                        margin = score(v["logits"], d["order"][j])
                        pred = 0 if abs(margin) <= 1e-12 else int(np.sign(margin))
                        tokens += sum(v["tokens"])
                    else:
                        pred = d["restore"][j]
                        tokens += int(d["cost_restore"][j])
                else:
                    pred = d["rule"][j] or d["depth"][j] or d["E"][j]
                    encoded += n if d["gap"][j] else 2*n
                    tokens += int(d["cost_E"][j])
                out[name].append(pred)
            cost[name] = dict(inputs=inputs, encoded_tiles=encoded, tiles=tiles, tokens=tokens)
    return {a: np.asarray(v) for a, v in out.items()}, cost


def main(source, run, pin, out):
    require(not out.exists(), "existing recount")
    res = load(run/"results.json", pin)
    blind = seal(run/"blind", res["blind"])
    seal(run/"views", blind["views"])
    d = array(run/"views/history.npz")
    raw = []
    if blind["raw"] != "none":
        seal(run/"iv_raw", blind["raw"])
        raw = load(run/"iv_raw/logits.json")
    pred, cost = reconstruct(d, raw)
    require(cost == res["budgets"]["iv"], "budget")
    y = truth(source, d)
    g, s, q = d["gap"], d["side"] != 0, d["question"]
    checked = comparisons = joint = 0
    for name, ix in (("all", np.ones_like(g)), ("gap", g), ("single", s), ("original", ~g),
                     ("extra", q & ~s), ("residual", g & ~(s | q)), ("overlap", s & q)):
        row = res["panels"][name]
        for a, v in pred.items():
            require(sum(v[ix] == y[ix]) == row["iv"]["correct"][a], "correct")
            votes = [d[m+"_"+a[0]] for m in ("q4", "q8")]+[v]
            bot = [sum(int(w[j] != y[j]) for w in votes) for j in np.flatnonzero(ix)]
            if a not in ("Q_L", "Q_N"):
                require([bot.count(i) for i in range(4)] == row["joint"][a], "joint")
                joint += 1
            checked += 1
        for label, item in row["iv"]["paired"].items():
            new, old = (pred[a][ix] == y[ix] for a in label.split("-"))
            require(item["gain"] == sum(new & ~old) and item["harm"] == sum(old & ~new), "contrast")
            comparisons += 1
    summary = dict(results=pin, code=digest(Path(__file__)), decisions=len(y)*len(pred),
                   correct_cells=checked, joint_cells=joint, paired_contrasts=comparisons, budgets=len(cost))
    dump(out, summary)
    print(summary)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("run", type=Path)
    cli.add_argument("pin")
    cli.add_argument("out", type=Path)
    main(**vars(cli.parse_args()))
