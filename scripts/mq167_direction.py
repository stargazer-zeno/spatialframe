"""Post-score diagnostic separating question direction and measurement choice.

python -B scripts/mq167_direction.py RUNS BLIND PIN FIT FIT_PIN SUMMARY AUDIT NEW_FOLDER
Seal diagnostic predictions inside NEW_FOLDER before merging training outcomes.
"""
import argparse
from pathlib import Path
import numpy as np
from mq8_data import DATA, digest, dump
from mq30_data import plan, decode
from mq77_inputs import load, seal
from mq77_policy import require
from mq101_audit import answers
from mq150_data import run, same, array
from mq167_audit import exhaustive, recount, draw
from mq167_fit import whitelist, fitted, fold_prediction
from mq167_lock import frozen, REPORTS
from mq167_policy import strata, NAMES, REPS, SEED
from mq167_score import slices, row


def oriented(z, tr, te, y):
    """Supply the original question sign, keeping the priority learner fixed."""
    sign = z["full"][:, 1]
    require(np.isin(sign[np.r_[tr, te]], (-1, 1)).all(), "direction")
    pred, rules = fold_prediction(z, tr, te, y*sign[tr])
    pred[:, 1:] *= sign[te, None]
    return pred, rules


def lock(root, z, out, parent):
    _, idx, _, _ = plan(run(root, "16_body"))
    keys = np.array([idx[i]["id"] for i in z["ids"]])
    path = DATA/"train_gold.jsonl"
    require(digest(path) == load(DATA/"manifest.json")["outputs"][path.name], "answer version")
    out.mkdir()
    learned, lists = np.zeros_like(z["full"]), []
    for f in range(4):
        tr, te = z[f"tr{f}"], z[f"te{f}"]
        allowed = whitelist(z, f, tr, te, keys)
        with path.open("rb") as stream:
            data = decode(stream, set(allowed))
        learned[te], records = oriented(z, tr, te, np.array([data[k] for k in allowed]))
        lists.append(records)
        del data
    sign = z["full"][:, 1]
    np.savez(out/"diagnostic.npz", fixed=learned, naive=z["naive"][:, 2]*sign)
    dump(out/"lists.json", lists)
    dump(out/"seal.json", dict(parent=parent, code=digest(Path(__file__)),
                                plan=digest(REPORTS/"mq167_semantic/direction.md"),
                                files={p.name: digest(p) for p in out.iterdir()}))
    return digest(out/"seal.json")


def check(z, y, lists, pred, summary, audit):
    oracle = summary["in_sample_only"]
    same([summary["seed"], summary["repetitions"]], [SEED, REPS])
    totals = np.zeros(3, int)
    for k, rows, cols in strata(z):
        x = z["x"][:, cols]
        target = y*z["full"][:, 1]
        h = oracle["cells"][k]
        same(h["semantic"], sum(z["full"][rows, 2] == y[rows]))
        best, _ = exhaustive(x[rows], y[rows])
        bound, _ = exhaustive(x[rows], target[rows])
        same([best, bound], [h["hits"], audit["post_score_given_sign"]["cells"][k]])
        totals += [h["semantic"], best, bound]
        for f in range(4):
            te = rows & (z["fold"] == f)
            tr = rows & ~te
            score, rules = exhaustive(x[tr], target[tr])
            item = lists[f][k]
            require(item["hits"] == score and
                    item["order"] == [[NAMES[cols[j]], s] for j, s in rules], "replay order")
            for i in np.flatnonzero(te):
                j, s = next((j, s) for j, s in rules if x[i, j])
                r = s*z["full"][i, 1]
                same(pred["fixed"][i], [cols[j], r, r*x[i, j]])
                same(pred["naive"][i], next(v for v in x[i] if v)*z["full"][i, 1])
    same(totals, [oracle["semantic"], oracle["max_fixed"], audit["post_score_given_sign"]["max_fixed"]])


def main(root, blind, pin, fit, fit_pin, result, audit, out):
    z = frozen(blind, pin)
    fixed, _ = fitted(fit, fit_pin, pin)
    summary, rec = load(result), load(audit)
    require(rec["summary"] == digest(result), "primary table")
    parent = [pin, fit_pin, digest(result), digest(audit)]
    post = lock(root, z, out, parent)
    print("sealed", post)
    require(seal(out, post)["parent"] == parent, "sealed predictions")
    pred = array(out/"diagnostic.npz")
    y, _ = answers(run(root, "16_body"), z["ids"])
    check(z, y, load(out/"lists.json"), pred, summary, rec)
    methods = dict(fixed_given_sign=pred["fixed"][:, 2], naive_given_sign=pred["naive"])
    for v in methods.values():
        same(abs(v), z["active"])
    tables = {}
    for k, m in slices(z, fixed).items():
        if k not in ("active", "geometry", "depth", "no_foot", "no_up", "hand", "foot", "leg"):
            continue
        table = row(z, y, m, methods, True)
        weights = draw(z["group"][m])
        a = z["full"][m, 2]
        for key, v in methods.items():
            b = v[m]
            for name, value in recount(a, b, y[m]).items():
                same(value, table[key][name])
            delta = (a == y[m]).astype(int)-(b == y[m]).astype(int)
            limits = np.quantile((weights @ delta)/weights.sum(1)*100, [.025, .975])
            np.testing.assert_allclose(limits, table[key]["ci_pp"], atol=1e-12, rtol=0)
        prior = summary["sections"][k]
        table["factorial"] = dict(default_positive=prior["naive"]["other"],
                                  default_signed=table["naive_given_sign"]["other"],
                                  semantic_positive=prior["positive"]["other"],
                                  semantic_signed=prior["positive"]["full"])
        tables[k] = table
        print(k, table["factorial"], "signed list", table["fixed_given_sign"]["other"],
              table["fixed_given_sign"]["ci_pp"])
    seal(out, post)
    dump(out/"direction.json", dict(post_score_only=True, sections=tables, seed=SEED, repetitions=REPS,
                                    primary=digest(result), checked_orders=4*(3*5040+2*40320)))
    print("direction", digest(out/"direction.json"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("runs", "blind", "pin", "fit", "fit_pin", "result", "audit", "out"):
        cli.add_argument(key, type=str if "pin" in key else Path)
    args = cli.parse_args()
    main(args.runs, args.blind, args.pin, args.fit, args.fit_pin, args.result, args.audit, args.out)
