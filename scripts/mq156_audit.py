"""Count same-side evidence on existing HICO training archives for MQ156.

python -B scripts/mq156_audit.py GEOMETRY PIN MQ154_PAIRS MQ154_SCORED MQ155_FINAL MQ38_RUN HAKE HALPE NEW
Writes private linkage diagnostics and aggregate feasibility tables. No pixels.
"""
import argparse
from collections import Counter
from pathlib import Path

from mq8_data import dump, digest
from mq32_hake import load_data
from mq44_actors import ROWS
from mq77_inputs import load, seal
from mq77_policy import require
from mq154_images import PAIRS
from mq156_geometry import PLAN, SPEC, RULES, assess
from mq156_pairs import keys, proxy, index, sections, enumerate_pairs, sensitivity

# The older receipt covered decisions only. Pin both archived payloads.
DECISIONS = "68c4dd786bbc1d403f2c3cc6a75da9e17d03f0484be18c37637bd41b7b93c8b0"
DETAIL = "8705a8faa8a64211de9c2b54a2c3df28a5eb1710be5dc1114de22a60bce53f28"
A155 = "8b84ff4b49cc6b7201a913d138511ba08c329dcc91365013dd917e9f48b34f54"


def check_geo(choice, outcome, old, old_scores):
    for k in RULES:
        r = outcome["methods"][k]
        previous = old_scores["outcome"][k]
        require(old["actions"][k] == choice[k] and previous["both"] == (r == "correct")
                and previous["same"] == (r == "reuse") and previous["swapped"] == (r == "swap")
                and previous["complete"] == (r != "abstain"), "MQ154 comparison")


def primary(pairs, prior, geometry, rows):
    given, truth, panel = [load(pairs/f) for f in ("given.json", "truth.json", "panel.json")]
    sample = {p["index"] for p in panel}
    require(len(sample) == len(panel) == 48, "panel")
    lookup, _ = index(rows)
    choices = load(geometry/"choices.json")
    old = load(prior/"decisions.json", DECISIONS)
    old_scores = load(prior/"detail.json", DETAIL)
    records, first = [], set()
    for i, (view, t, pred) in enumerate(zip(given, truth, choices, strict=True)):
        g, links = key = keys(view, t["target"])
        ref = proxy([lookup.get((g, p, o), []) for p, o in links])
        require(ref["available"] == t["proxies"], "legacy counts")
        if ref["side"] in ("same", "different"):
            first.add(key)
        outcome = assess(view["people"], view["pool"], pred, t["target"])
        item = dict(file=view["file"], noun=view["noun"], panel=i in sample, **ref, **outcome)
        check_geo(pred, item, old["given_all"][str(i)], old_scores["given_all"][str(i)])
        if i in sample:
            check_geo(pred, item, old["given_sample"][str(i)], old_scores["given_sample"][str(i)])
        records.append(item)
    require(len(records) == 170 and len(first) == 23, "primary")
    summary = {}
    for k, flag in (("all", None), ("panel", True), ("other", False)):
        summary[k] = sections([r for r in records if flag is None or r["panel"] == flag])
    for k, hits, coverage in (("all", (165, 156, 159, 167), (113, 34, 23)),
                              ("panel", (48, 47, 47, 48), (30, 9, 9))):
        result = summary[k]
        require(tuple(result["all"]["methods"][m]["correct"] for m in RULES) == hits and
                tuple(result["coverage"][str(j)] for j in range(3)) == coverage, "fixed totals")
    return summary, first, records


def detected(folder, records):
    details = load(folder/"details.json")
    require(set(details) == {str(i) for i, r in enumerate(records) if r["panel"]}, "fixed subset")
    out = {k: Counter() for k in ("all", "same", "different", "missing", "ambiguous")}
    labels = dict(same="same_side", different="different_sides", missing="incomplete", ambiguous="uncertain")
    for i, old in details.items():
        ref = records[int(i)]
        require(labels[ref["side"]] == old["proxy"] and ref["noun"] == old["noun"], "earlier proxy")
        stats = Counter(old["ceiling"])
        stats["n"] = 1
        for policy in ("score", "support", "nearest"):
            r = old["policies"][policy]
            stats[policy] = r["horizontal"]["both"]
            stats[policy+"_both_people"] = r["pair"]
            stats[policy+"_available"] = r["feasible"]
            stats[policy+"_unanswered_slots"] = r["horizontal"]["no_option"]
        for k in ("all", ref["side"]):
            out[k].update(stats)
    require([out[k]["n"] for k in ("same", "different", "missing")] == [7, 2, 39]
            and [out["all"][k] for k in ("feasible", "horizontal", "score", "support", "nearest")]
            == [23, 22, 16, 21, 20], "MQ155 comparison")
    return out


def run(geometry, pin, pairs, prior, automatic, archive, hake, halpe, out):
    meta = seal(geometry, pin)
    require(meta["pairs"] == PAIRS and meta["plan"] == PLAN == digest(SPEC)
            and meta["code"] == digest(Path(__file__).with_name("mq156_geometry.py")), "sealed decisions")
    for folder, expected in ((pairs, PAIRS), (automatic, A155)):
        seal(folder, expected)
    main, offset = [load(archive/(k+"_rows.json"), ROWS[k]) for k in ("main", "offset")]
    require(len(main) == 4657, "MQ38")
    fixed, first, records = primary(pairs, prior, geometry, main)
    auto = detected(automatic, records)
    data = load_data(hake, halpe)
    full, base = enumerate_pairs(data, main, 0, first)
    variant, shifted = enumerate_pairs(data, offset, 1, set())
    out.mkdir()
    dump(out/"primary.json", records)
    for k, group in (("main", base), ("offset", shifted)):
        dump(out/(k+"_audit.json"), [dict(identity=i, result=r) for i, r in group.items()])
    dump(out/"summary.json", dict(primary=fixed, detected=auto, census=full, offset=variant,
                                  sensitivity=sensitivity(base, shifted)))
    dump(out/"seal.json", dict(plan=PLAN, geometry=pin, historical=[PAIRS, DECISIONS, DETAIL, A155], proxy=ROWS,
                               code={k: digest(Path(__file__).with_name(k)) for k in
                                     ("mq156_geometry.py", "mq156_pairs.py", "mq156_audit.py")},
                               files={k: digest(out/k) for k in
                                      ("summary.json", "primary.json", "main_audit.json", "offset_audit.json")}))
    for k, summary in (("primary", fixed["all"]), ("strict", full["strict"]),
                       ("offset", variant["strict"])):
        same = summary["same"]
        print(k, summary["proxy"], "same", same["photos"], "order", same["order"],
              "hard", same["hard"], "all miss", same["missed_by_all"])
    print("detected same", auto["same"])
    print("seal", digest(out/"seal.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in "geometry pin pairs prior automatic archive hake halpe out".split():
        p.add_argument(key, type=str if key == "pin" else Path)
    run(**vars(p.parse_args()))
