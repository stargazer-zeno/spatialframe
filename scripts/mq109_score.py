"""Score MQ109 frozen candidate assignments, separating object and contact-hand errors.

python -B scripts/mq109_score.py RUN BLIND_PIN MQ106 MQ88 MQ105 NEW_JSON
The two mixed outcomes are post-hoc diagnostics. No prediction is substituted.
"""
import argparse
from collections import Counter
from pathlib import Path

from mq8_data import digest, dump
from mq77_inputs import load, seal
from mq77_policy import require
from mq89_stats import compare
from mq106_inputs import REGISTRY, PAIR, SEED
from mq107_detect import INPUT
from mq107_score import match, convert
from mq108_check import object_ok
import mq109_read as reader
from mq109_select import MODES, PLAN

TESTS = ("PF", "PN", "PO", "PG", "NF", "OF", "GF")
METRICS = ("object", "hand", "both", "strict", "B", "V", "U", "T", "reachable")


def outcomes(choice, record, truth, hand_ref, gold):
    mapping, orientation = match(choice["regions"]["same"], hand_ref)
    per = {}
    for k in MODES:
        idx = choice["selected"][k]
        box = None if idx is None else choice["boxes"][idx]
        obj = object_ok(box, truth)
        votes = record["panels"][k]["votes"]
        hand = convert(votes, mapping)
        ok = hand["S"] == gold
        counts = dict(object=obj, hand=ok, both=obj and ok, strict=obj and
                      votes["S"]*orientation == gold, reachable=obj and gold in mapping)
        counts.update({arm: obj and hand[arm] == gold for arm in "BVUT"})
        per[k] = counts
    return per


def tally(rows, pairs, table, label, boot):
    # The table already stores correctness flags. Compare against the unit value 1
    # while preserving participant/fold membership from the genuine evaluation rows.
    flags = {q: {k: entry[k][label] for k in MODES} for q, entry in table.items()}
    return compare(rows, flags, pairs, TESTS if boot else ("PF",), boot=boot)


def run(folder, pin, prior, registry, pairing, out):
    meta = seal(folder/"blind", pin)
    require(meta["code"] == digest(Path(reader.__file__)) and meta["plan"] == digest(PLAN), "design")
    plan = seal(folder/"selection", meta["selection"])
    table = load(folder/"selection/choices.json")
    predictions = load(folder/"blind/votes.json")
    seal(prior/"visor", INPUT)
    photos, links = [load(prior/"visor"/f) for f in ("prompts.json", "join.json")]
    rows = load(registry/"data/rows.json", REGISTRY)
    pairs = [tuple(map(tuple, g)) for g in load(pairing/"contact/pairs.json", PAIR)]
    queries = [(q,) for g in pairs for q in g]
    require(len(pairs) == 397 and len(set(queries)) == 794, "denominator")
    checks, mixed, coverage = {}, {}, {k: Counter() for k in MODES}
    for c, r, p, link in zip(table, predictions, photos, links, strict=True):
        i, j = q = link["i"], link["j"]
        require(c["sha"] == r["sha"] == p["sha"] and q not in checks, "wrong image")
        checks[q] = t = outcomes(c, r, p["box"], link["hands"], rows[i]["gold"][j])
        mixed[q] = dict(F=t["F"]["both"], P=t["P"]["both"],
                        X=t["P"]["object"] and t["F"]["hand"],
                        Y=t["F"]["object"] and t["P"]["hand"])
        for k, counter in coverage.items():
            selected = c["selected"][k]
            counter["selected"] += int(selected is not None)
            counter["routed"] += int(r["panels"][k]["ask"])
            counter["changed"] += int(selected != c["selected"]["F"])
            counter["changed_slot"] += int(r["panels"][k]["votes"]["S"] != r["panels"]["F"]["votes"]["S"])
            counter["rank2"] += int(selected == 1)
            counter["rank3plus"] += int(selected is not None and selected >= 2)
    require(len(checks) == 764 and sum(all(q in checks for q in g) for g in pairs) == 382 and
            all(v["selected"] == 680 and v["changed"] == plan["changed"][k] for k, v in coverage.items()),
            "coverage")
    for q, in queries:
        checks.setdefault(q, {k: dict.fromkeys(METRICS, False) for k in MODES})
        mixed.setdefault(q, dict.fromkeys("FPXY", False))
    weight = [dict(person=r["person"], fold=r["fold"], gold=[1]*len(r["gold"])) for r in rows]
    panels = {}
    for label in METRICS:
        panels[label] = dict(pairs=tally(weight, pairs, checks, label, label in ("object", "both")),
                             queries=tally(weight, queries, checks, label, label == "both"))
    modes = {q: {m: x["P"][m] for m in ("both", "B", "V", "U", "T")} for q, x in checks.items()}
    within = compare(weight, modes, pairs, [("both", m) for m in "BVUT"], boot=True)
    cross = {k: compare(weight, mixed, groups, ("XF", "PX", "YF", "PY"))
             for k, groups in (("pairs", pairs), ("queries", queries))}
    require([panels[k]["pairs"]["hits"]["F"] for k in ("object", "hand", "both", "reachable")]
            == [105, 102, 49, 86] and panels["both"]["queries"]["hits"]["F"] == 234,
            "MQ108 baseline")
    primary = panels["both"]["pairs"]
    result = dict(plan=meta["plan"], seal=pin, code=digest(Path(__file__)), seed=SEED,
                  coverage=coverage, capture=meta["stats"], results=panels, within=within, mix=cross,
                  passes=primary["changes"]["P-F"]["net"] > 0)
    dump(out, result)
    print(out.resolve(), result["passes"])
    for label, v in panels.items():
        print(label, v["pairs"]["hits"], v["queries"]["hits"])
    print(primary["changes"]["P-F"], cross["pairs"]["hits"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("pin")
    ap.add_argument("paths", nargs=4, type=Path)
    a = ap.parse_args()
    run(a.folder, a.pin, *a.paths)
