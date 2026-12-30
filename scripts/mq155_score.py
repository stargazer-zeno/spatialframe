"""Score frozen MQ155 assignments against existing HICO training pairs.

python -B scripts/mq155_score.py CHOICES PIN MQ154_PAIRS MQ154_SCORED MQ38_RUN MQ90_REQUESTS NEW
Writes a private audit table and a public aggregate. No image inference or fitting.
"""
import argparse
from collections import defaultdict
from pathlib import Path

from mq8_data import digest, dump
from mq44_actors import ROWS
from mq77_inputs import load, seal
from mq77_policy import require
from mq90_detect import requests as old_requests
from mq154_images import PAIRS
from mq155_choose import POLICIES, ALLOCATION, PLAN, SPEC, IMAGES, DETECT
from mq155_eval import compare, focused, score, summarize

OLD = "68c4dd786bbc1d403f2c3cc6a75da9e17d03f0484be18c37637bd41b7b93c8b0"
DETAIL = "8705a8faa8a64211de9c2b54a2c3df28a5eb1710be5dc1114de22a60bce53f28"


def check_old(row, result, decision, old):
    base = row["choices"]["score"]
    require(base["indices"] == list(range(min(2, len(row["people"])))) and
            row["objects"] == decision["objects"] and row["people"][:2] == decision["actors"],
            "base input replay")
    p = result["policies"]["score"]
    require(p["pair"] == old["info"]["actors_available"] and
            p["feasible"] == old["info"]["can_pair"], "actor replay")
    for k in ("horizontal", "cover"):
        require(base["actions"][k] == decision["actions"][k], "allocation replay")
        now, prev = p[k], old["outcome"][k]
        require(now["both"] == prev["both"] and now["old_single"] == prev["singles"]
                and now["repeat"] == prev["same"] and now["swapped"] == prev["swapped"]
                and (now["no_option"] == 0) == prev["complete"], "score replay")


def proxy_key(photo, size, noun, person, obj):
    return photo, tuple(size), noun, tuple(person), tuple(obj)


def proxies(prior):
    sides = defaultdict(set)
    for r in load(prior/"main_rows.json", ROWS["main"]):
        key = proxy_key(r["photo"], r["size"], r["name"], r["box"], r["obj"])
        sides[key].add(r["side"])
    return sides


def group(sides, view, targets):
    a, b = [sides.get(proxy_key(view["file"], view["size"], view["noun"], p, t), set())
            for p, t in zip(view["people"], targets["target"], strict=True)]
    n = int(bool(a))+int(bool(b))
    require(n == targets["proxies"], "proxy join")
    if n < 2:
        return "incomplete"
    if len(a) != 1 or len(b) != 1:
        return "uncertain"
    return "same_side" if a == b else "different_sides"


def run(blind, pin, pairs, previous, prior, old, out):
    meta = seal(blind, pin)
    require(meta["plan"] == digest(SPEC) == PLAN and meta["detect"] == DETECT
            and meta["images"] == IMAGES and meta["code"] == digest(
                Path(__file__).with_name("mq155_choose.py")), "decision seal")
    rows = load(blind/"choices.json")
    require(len(rows) == len({r["sha"] for r in rows}) == 48, "decision count")
    seal(pairs, PAIRS)
    views, truth = load(pairs/"given.json"), load(pairs/"truth.json")
    panel = {r["sha"]: r["index"] for r in load(pairs/"panel.json")}
    require(set(panel) == {r["sha"] for r in rows} and len(set(panel.values())) == 48
            and len({views[i]["file"] for i in panel.values()}) == 48, "fixed population")
    old_views = load(previous/"decisions.json", OLD)["detected_both"]
    old_hits = load(previous/"detail.json", DETAIL)["detected_both"]
    historic = {r["sha"] for r in old_requests(old)}
    sides = proxies(prior)
    scored = {}
    for row in rows:
        i = panel[row["sha"]]
        v, t = views[i], truth[i]
        item = score(row, v["people"], t["target"], v["size"])
        check_old(row, item, old_views[str(i)], old_hits[str(i)])
        item.update(proxy=group(sides, v, t), noun=v["noun"], previous=row["sha"] in historic,
                    contested=len(row["people"]) >= 3 and len(row["objects"]) >= 2)
        scored[str(i)] = item
    all_rows = list(scored.values())
    result = summarize(all_rows)
    require(sum(r["previous"] for r in all_rows) == 2, "known overlap")
    result["paired"] = {mode: {p: compare(all_rows, p, mode) for p in POLICIES if p != "support"}
                        for mode in ALLOCATION}
    groups = dict(no_overlap=[r for r in all_rows if not r["previous"]],
                  other_nouns=[r for r in all_rows if r["noun"] not in ("bicycle", "umbrella")],
                  contested=[r for r in all_rows if r["contested"]])
    for key in ("same_side", "different_sides", "incomplete", "uncertain"):
        groups[key] = [r for r in all_rows if r["proxy"] == key]
    result["groups"] = {k: focused(v) for k, v in groups.items()}
    result["by_noun"] = {n: focused([r for r in all_rows if r["noun"] == n])
                         for n in sorted({r["noun"] for r in all_rows})}
    out.mkdir()
    dump(out/"details.json", scored)
    dump(out/"summary.json", result)
    dump(out/"seal.json", dict(plan=PLAN, blind=pin, pairs=PAIRS, old=OLD, old_hits=DETAIL,
                               source=ROWS["main"], historical=digest(old),
                               code={k: digest(Path(__file__).with_name(k)) for k in
                                     ("mq155_choose.py", "mq155_eval.py", "mq155_score.py")},
                               files={k: digest(out/k) for k in ("summary.json", "details.json")}))
    print("MQ154 replay MATCH on both actions and scores", len(rows))
    print("ceilings", result["ceilings"])
    for p, totals in result["totals"].items():
        print(p, totals["pair"], totals["feasible"], [(k, totals[k]["both"], totals[k]["single"])
                                                      for k in ALLOCATION])
    print("primary", result["paired"]["horizontal"]["score"]["joint"])
    print("seal", digest(out/"seal.json"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in "blind pin pairs previous prior old out".split():
        cli.add_argument(arg, type=str if arg == "pin" else Path)
    run(**vars(cli.parse_args()))
