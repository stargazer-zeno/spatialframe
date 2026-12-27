"""Score sealed third-query decisions and component changes on HICO training data.

python -B scripts/mq77_score.py DATA ROUTES NEW_DIR
Produces public aggregates and a local receipt. Does not update the policies.
"""
import argparse
from pathlib import Path

import numpy as np

from mq8_data import digest, dump
from mq77_inputs import MODELS, PROTOCOL, load, seal
from mq77_policy import bound, require, sign
from mq77_factor import cells, compare, supplied
from mq77_select import read_bank
import mq77_policy
import mq77_select


def evaluate(d, visible, actions, name):
    y, noun, answers = d["y"], d["noun"], d["answers"]
    n = len(y)
    predictions = {}
    scores = {}
    for method, route in actions.items():
        require(route.dtype == bool and route.shape == (n,), "binary allocation")
        pred = answers[np.arange(n), route.astype(int)]
        predictions[method] = pred == y
        scores[method] = dict(correct=int((pred == y).sum()), unanswered=int((pred == 0).sum()),
                              D_calls=int(route.sum()), logical=3*n,
                              tokens=int(d[name][np.arange(n), route.astype(int)].sum()))
        if method in ("A", "D"):
            scores[method]["without_probe"] = dict(logical=2*n,
                tokens=int(d["usual"][:, int(method == "D")].sum()))
    comp = {method + "_minus_" + baseline: compare(hit, predictions[baseline], noun)
            for method, hit in predictions.items() for baseline in ("A", "D", "margin", "conflict")
            if method != baseline and (method in ("own", "cross") or baseline == "A")}
    n_a, n_d = [int((sign(m) == y).sum()) for m in visible.T]
    paired = bound(visible, answers, y, noun)
    average = .5 * (scores["A"]["correct"] + scores["D"]["correct"])
    return dict(scores=scores, ceilings=paired, random_expected=average,
                first_A=n_a, first_D=n_d, contrasts=comp)


def decision(runs):
    case = runs["hash"]
    primary = [case["contrasts"]["own_minus_" + k] for k in ("A", "D", "margin", "conflict")]
    return dict(intervals=all(r["ci"][0] > 0 for r in primary),
                leave_one_out=all(r["leave_one_noun"][0] > 0 for r in primary),
                fixed_starts=all(v["scores"]["own"]["correct"] >= v["ceilings"]["fixed"]
                                 for k, v in runs.items() if k != "hash"),
                cross=all(v["scores"]["cross"]["correct"] >= v["ceilings"]["fixed"]
                          for v in runs.values()))


def score(data, routes, out):
    r = load(routes / "seal.json")
    require(r["code"] == digest(Path(mq77_select.__file__)) and
            r["policy"] == digest(Path(mq77_policy.__file__)), "policy files")
    meta = seal(data, r["data"])
    require(meta["protocol"] == digest(PROTOCOL), "protocol mismatch")
    rules = load(routes / "routes.json", r["files"]["routes.json"])
    study, factors, criteria = {}, {}, {}
    for key in MODELS:
        manual = read_bank(data / (key + "_supplied.npz"), meta)
        factors[key] = {k: supplied(manual, common=k == "common") for k in ("full", "common")}
        panels = {}
        for block, tag in enumerate(("source", "transfer")):
            vis = read_bank(data / f"{key}_{block}_first.npz", meta)
            d = read_bank(data / f"{key}_{block}_out.npz", meta)
            runs = {}
            for name, visible in vis.items():
                actions = read_bank(routes / f"{key}_{block}_{name}.npz", r)
                runs[name] = evaluate(d, visible, actions, name)
            if block == 0:
                require(runs["hash"]["ceilings"] == rules["source"][key], "source change")
            elif rules["trained"]:
                criteria[key] = decision(runs)
            decomposition, _, _ = cells(sign(d["a"].mean(axis=1)) * d["pose"],
                                         -d["pose"], d["y"], -d["ref"])
            require(decomposition["both_correct"] + decomposition["cancelled"]
                    == runs["hash"]["scores"]["A"]["correct"], "identity map")
            panels[tag] = dict(runs=runs, decomposition=decomposition,
                               located=int(d["located"].sum()), nouns=len(set(d["noun"])))
            print(key, tag, "n", len(d["y"]),
                  {k: v["correct"] for k, v in runs["hash"]["scores"].items()},
                  "ceilings", runs["hash"]["ceilings"])
        study[key] = panels
    advance = bool(rules["trained"] and len(criteria) == 2
                   and all(all(v.values()) for v in criteria.values()))
    print("Transfer checks", criteria, "advance", advance)
    out.mkdir()
    dump(out / "summary.json", dict(automatic=study, criteria=criteria, advance=advance,
         estimated=rules["trained"], seed=20261227, versions=meta["versions"]))
    dump(out / "factors.json", factors)
    dump(out / "seal.json", dict(data=r["data"], routes=digest(routes / "seal.json"),
         code=digest(Path(__file__)), files={p.name: digest(p) for p in out.glob("*.json")}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "routes", "out"):
        parser.add_argument(name, type=Path)
    score(**vars(parser.parse_args()))
