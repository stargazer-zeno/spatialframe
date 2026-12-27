"""Deploy frozen controllers with metered reads and no target labels.

python -B scripts/mq69_replay.py ROOT
One private trace per model, transfer cohort and starting palette.
"""
import argparse
from pathlib import Path
import numpy as np
import mq69_agent
import mq69_fit
import mq69_data
from mq8_data import digest
from mq16_fit import require
from mq25_score import sign
from mq61_score import array
from mq69_data import KEYS, check, seal
from mq69_agent import SEEDS, ARMS, Environment, act

MODES = ("hash", "red", "blue")
COHORTS = ("held", "mirror")
SAMPLES = tuple("seed"+str(s) for s in SEEDS)
NAMES = ARMS+SAMPLES


def palette(bank, mode):
    require(mode in MODES, "palette")
    return bank["j"] if mode == "hash" else np.full(len(bank["h"]), int(mode == "blue"))


def policy(bank, mode, arm, weights):
    require(not {"y", "ref"} & set(bank), "no labels accepted")
    h, single = bank["h"], bank["single"]
    n = len(h)
    paired = np.flatnonzero(h)
    fallback = (h == 0) & (single == 0)
    calls = np.zeros((n, 3), bool)
    use_direct = np.zeros(n, bool)
    if arm == "D":
        calls[:, 2] = True
        return sign(bank["direct"].mean(1)), calls, np.ones(n, bool)
    out = single.copy()
    out[fallback] = sign(bank["direct"][fallback].mean(1))
    calls[fallback, 2] = True
    use_direct[fallback] = True
    env = Environment(bank["screen"][paired], bank["direct"][paired], h[paired],
                      palette(bank, mode)[paired])
    pred, chosen = act(env, arm, weights)
    use_direct[paired[chosen]] = True
    out[paired], calls[paired] = pred, env.paid
    return out, calls, use_direct


def run(root):
    data, fit, out = (root/k for k in ("data", "fit", "predictions"))
    check(data, mq69_data.__file__)
    meta = check(fit, mq69_fit.__file__)
    require(meta["inputs"] == digest(data/"seal.json") and
            meta["agent"] == digest(Path(mq69_agent.__file__)), "fit mismatch")
    out.mkdir()
    for model in KEYS:
        trained = array(fit/(model+".npz"))
        for cohort in COHORTS:
            bank = array(data/(model+"_"+cohort+".npz"))
            for mode in MODES:
                items = {}
                for name in NAMES:
                    arm = "O" if name in SAMPLES else name
                    w = trained["O"][SAMPLES.index(name)] if name in SAMPLES else trained.get(
                        arm, trained["O"]).mean(0)
                    pred, calls, route = policy(bank, mode, arm, w)
                    items[name] = pred
                    items[name+"_calls"] = calls
                    items[name+"_direct"] = route
                np.savez(out/(model+"_"+cohort+"_"+mode+".npz"), **items)
                print(model, cohort, mode, items["O_calls"].sum(0), int(sum(items["O_direct"])))
    seal(out, __file__, fit=digest(fit/"seal.json"), inputs=digest(data/"seal.json"),
         agent=digest(Path(mq69_agent.__file__)))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    run(cli.parse_args().root)
