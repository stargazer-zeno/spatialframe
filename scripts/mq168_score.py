"""Independent MQ168 score entry. Only this command opens the pinned native reference.

python -B scripts/mq168_score.py FIT PIN REPLAY REPLAY_PIN NEW_FOLDER
Validates complete frozen panels first. Never passes outcomes back to prediction.
"""
import argparse
from collections import Counter
from pathlib import Path
import numpy as np
from annotation.native_official import score
from mq8_data import digest, dump
from mq77_inputs import load
from mq77_policy import require
from mq145_pairs import LETTERS, MODELS
from mq147_score import reference
from mq150_data import same
from mq168_fit import REPORTS
from mq168_policy import METHODS, encode
from mq168_replay import METRICS, frozen


def validate(rows, z, files):
    live = z["active"]
    same(live, np.isin(z["kind"], ["geometry", "depth"]))
    require(live.dtype == bool and len(rows) == len(live) and
            set(files) == set(MODELS) and len({r["uid"] for r in rows}) == len(rows), "roster")
    for m in MODELS:
        panel = files[m]
        require(set(panel) == set(METHODS), "methods")
        for i, k in enumerate(METHODS):
            expected = encode(rows, panel["Full"], live, z["triples"][:, i, 2])
            require(panel[k] == expected, "mismatched shift, letter or fallback")


def hits(rows, refs, panel, circular):
    """Check the official numerator and also align individual predictions by identity."""
    by_id = {r["id"]:r for r in refs}
    require(len(by_id) == len(rows) == len(refs) and set(by_id) == {r["key"] for r in rows},
            "original reference keys")
    correct, answered, family, j = [], [], Counter(), 0
    for r in rows:
        ref = by_id[r["key"]]
        n = len(r["options"])
        require(n == ref["n"] and ref["family"] == r["family"] and ref["answer"] in tuple(LETTERS[:n]),
                "reference order or family")
        complete, good = True, True
        for shift in range(n if circular else 1):
            rec = panel[j]
            j += 1
            v = rec["prediction"]
            require(rec["id"] == r["key"] and rec["shift"] == shift and type(rec["shift"]) is int
                    and v in ("", *LETTERS[:n]), "order or answer")
            complete &= bool(v)
            good &= bool(v) and (LETTERS.index(v)+shift) % n == LETTERS.index(ref["answer"])
        correct.append(good)
        answered.append(complete)
        family[r["family"]] += int(good)
    counts = score(refs, panel, circular)
    require(len(panel) == j and counts["correct"] == sum(correct) and counts["total"] == len(rows)
            and counts["by_family_correct"] == dict(family)
            and counts["by_family_total"] == dict(Counter(q["family"] for q in rows)), "official counts")
    return np.array(correct), np.array(answered), counts


def evaluate(rows, z, files, refs):
    arrays, tables = {}, {}
    for label in METRICS:
        ok = np.zeros((len(rows), len(METHODS), len(MODELS)), bool)
        done = np.zeros_like(ok)
        result = {}
        for j, m in enumerate(MODELS):
            result[m] = {}
            for i, k in enumerate(METHODS):
                ok[:, i, j], done[:, i, j], result[m][k] = hits(
                    rows, refs, files[m][k][label], label == "circular")
        a = z["active"]
        require(done[a].all() and not (ok & ~done).any(), "blank tool answer")
        same(ok[a], np.repeat(ok[a, :, :1], 3, axis=2))
        same(ok[~a], np.repeat(ok[~a, :1], len(METHODS), axis=1))
        same(done, np.repeat(done[:, :1], len(METHODS), axis=1))
        if label == "circular":
            require(not (ok & ~arrays["original"]).any(), "cycle consistency")
            same(ok[a], arrays["original"][a])
        arrays[label], arrays[label+"_answered"] = ok, done
        tables[label] = result
    return tables, arrays


def main(fit, pin, replay, replay_pin, out):
    rows, z, files = frozen(fit, pin, replay, replay_pin)
    validate(rows, z, files)
    require(len(rows) == 1107 and sum(z["active"]) == 143 and
            sum(len(r["options"]) for r in rows) == 2770, "frozen counts")
    old = load(REPORTS/"mq149_full/results.json")
    out.mkdir()
    refs, version = reference()
    tables, arrays = evaluate(rows, z, files, refs)
    del refs
    for k in METRICS:
        for m in MODELS:
            require(tables[k][m]["Full"] == old[k]["official"][m]["Full"], "historical score")
    np.savez(out/"outcomes.npz", **arrays)
    dump(out/"official.json", tables)
    dump(out/"seal.json", dict(replay=replay_pin, reference=version, code=digest(Path(__file__)),
                                files={p.name: digest(p) for p in out.iterdir()}))
    print("verified 36 official panels and all historical Full counts")
    print("sealed", digest(out/"seal.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("fit", "pin", "replay", "replay_pin", "out"):
        p.add_argument(k, type=str if "pin" in k else Path)
    args = p.parse_args()
    main(args.fit, args.pin, args.replay, args.replay_pin, args.out)
