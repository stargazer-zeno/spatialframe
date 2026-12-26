"""Replay the locked MQ65 schedule and save predictions before scoring.

python -B scripts/mq65_route.py ROOT
The same two direct-answer requests serve all missing candidate pairs.
"""
import argparse
from pathlib import Path
import numpy as np
from mq16_fit import require
from mq25_score import sign
from mq61_score import array
import mq65_data
import mq65_schedule
from mq65_data import KEYS, MODES, seal, check, digest
from mq65_schedule import BUDGETS, ACTIONS


def supply(bank, c, ix, choice):
    """Archived margins already encode the screen palette sign."""
    require(len(ix) == len(choice) and np.isin(choice, range(4)).all(), "request")
    response = np.zeros(len(ix))
    for alt, key, orientation in ((0, "frame", "h"), (1, "question", "g")):
        use = choice//2 == alt
        rows = ix[use]
        h = c[orientation][rows]
        require((h != 0).all() and (not alt or c["changed"][rows].all()), "unavailable")
        response[use] = bank[key][rows, choice[use] % 2]*h
    require(np.isfinite(response).all(), "response")
    return response


def policy(p, arm, budget, direct, query):
    use = p["random" if arm in "ZW" else "rank"] < budget
    require(use.sum() == budget, "budget")
    value = p["initial"].copy()
    action = p[arm][use]
    if budget:
        z = query(p["ix"][use], action)
        if arm == "U":
            value[use] = z
        elif arm == "V":
            value[use] = np.where(action >= 2, z, (value[use]+z)/2)
        else:
            value[use] = (value[use]+z)/2
    result = direct.copy()
    result[p["ix"]] = sign(value)
    return result


def replay(c, bank, p):
    direct = sign(bank["direct"].mean(1))
    pred = dict(D=direct, H=bank["H"], BBh=bank["BBh"], B=np.where(c["h"] != 0, bank["BBh"], direct))

    def query(ix, choice):
        return supply(bank, c, ix, choice)

    np.testing.assert_array_equal(p["initial"], query(p["ix"], p["j"]))
    for arm in ACTIONS:
        for budget in BUDGETS:
            pred[arm+str(budget)] = policy(p, arm, budget, direct, query)
    pred["O"], pred["F"] = pred["R0"], pred["R251"]
    np.testing.assert_array_equal(pred["F"], np.where(c["h"] == 0, direct,
                                  sign(c["h"]*bank["frame"].mean(1))))
    np.testing.assert_array_equal(pred["W251"], pred["T251"])
    return pred


def run(root):
    data, folder = root/"data", root/"schedule"
    check(data, mq65_data)
    require(check(folder, mq65_schedule)["data"] == digest(data/"seal.json"), "schedule")
    c = array(data/"common.npz")
    out = root/"predictions"
    out.mkdir()
    for k in KEYS:
        bank = array(data/(k+"_bank.npz"))
        for mode in MODES:
            name = k+"_"+mode+".npz"
            pred = replay(c, bank, array(folder/name))
            require(all(x.shape == (369,) and np.isin(x, (-1, 0, 1)).all() for x in pred.values()),
                    "predictions")
            np.savez(out/name, **pred)
            print(k, mode, len(pred), "sealed decisions per question")
    seal(out, __file__, schedule=digest(folder/"seal.json"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    run(**vars(cli.parse_args()))
