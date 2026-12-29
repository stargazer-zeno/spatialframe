"""Score a verified full MQ146 delivery once the platform job has succeeded.

python -B scripts/mq147_score.py BASE MQ139 RUN CHECK RECEIPT_SHA256 NEW
Reads only the fixed test reference after receipt validation. Keep outputs local.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

from mq8_data import dump, digest
from mq77_policy import require
from mq139_contract import potential
from mq139_inventory import BASE, MANIFEST, pinned
from mq139_overlap import data
from mq145_pairs import ARMS, MODELS, VIEWS, CONTRASTS, evaluate, outcomes, REPS
from mq146_freeze import DATA
from mq147_receipt import snapshot, panels, limits


def strata(rows, prior):
    splits, _ = data(prior / "data", DATA)
    earlier = {r["question"] for s in ("train", "dev") for r in splits[s]}
    labels = []
    for r, link in zip(rows, splits["test"], strict=True):
        require(all(r[k] == link[k] for k in ("uid", "key", "sha", "question", "options", "family")),
                "official roster differs")
        labels.append(dict(route=potential(r["question"], r["part"]),
                           wording="seen" if r["question"] in earlier else "other"))
    require(Counter(x["wording"] for x in labels) == {"seen": 478, "other": 629}
            and Counter(x["route"] for x in labels) ==
            {"geometry": 147, "direction": 77, "unchanged": 883}, "strata")
    return labels


def reference():
    version = "native_official_v3"
    folder = BASE / version
    manifest = json.loads(pinned(folder / "manifest.json", MANIFEST[version]))
    pin = manifest["outputs"]["test_gold.jsonl"]
    records = pinned(folder / "test_gold.jsonl", pin)
    return [json.loads(line) for line in records.splitlines()], pin


def influence(delta, groups):
    """Net correct counts after leaving each entire group out, with no selection."""
    totals = Counter()
    for d, group in zip(delta, groups, strict=True):
        totals[group] += int(d)
    net = sum(totals.values())
    kept = [net - x for x in totals.values()]
    return dict(units=len(totals), positive=sum(v > 0 for v in totals.values()),
                negative=sum(v < 0 for v in totals.values()), low=min(kept), high=max(kept),
                erase_gain=sum(v <= 0 for v in kept) if net > 0 else None)


def diagnostic(delta, full, base, labels, groups):
    result = dict(gain_from_blank=int(((delta > 0) & ~base).sum()),
                  harm_to_blank=int(((delta < 0) & ~full).sum()))
    for k in ("route", "wording"):
        table = {}
        for key in sorted({x[k] for x in labels}):
            x = delta[[r[k] == key for r in labels]]
            table[key] = dict(n=len(x), gain=int((x > 0).sum()), harm=int((x < 0).sum()),
                              net=int(x.sum()))
        require(sum(x["net"] for x in table.values()) == delta.sum(), "partition")
        result[k] = table
    result["leave_one_out"] = {k: influence(delta, [g[k] for g in groups]) for k in VIEWS}
    return result


def calculate(rows, files, labels, refs, reps=REPS):
    require(len(rows) == len(labels), "diagnostic rows")
    groups = [dict(uid=r["uid"], **r["groups"]) for r in rows]
    report, traces = evaluate(rows, groups, refs, files, reps)
    possible = limits(rows, files)
    i, j = ARMS.index("Full"), ARMS.index("M")
    for metric in ("original", "circular"):
        hit, answered, _ = outcomes(rows, refs, files, metric == "circular")
        primary = report[metric]["by_group"]["primary"]["comparisons"]
        details = {}
        for m, model in enumerate(MODELS):
            delta = hit[:, i, m].astype(int) - hit[:, j, m].astype(int)
            lim = possible[metric][model]
            require(lim["low"] <= int(delta.sum()) == primary["M"]["net"][m] <= lim["high"],
                    "net outside label-free bounds")
            details[model] = diagnostic(delta, answered[:, i, m], answered[:, j, m], labels, groups)
            for r, d in zip(rows, delta, strict=True):
                traces[metric][r["uid"]].setdefault("full_minus_m", {})[model] = int(d)
        report[metric]["full_minus_m"] = details
        report[metric]["possible"] = possible[metric]
    return report, traces


def render(report):
    lines = ["# MirrorQA paired results", "",
             "Historical exposure applies. Each contrast subtracts the comparator from Full.",
             "Only original order and primary groups are primary. Holm families have 3 and 15 tests.",
             "Intervals are individual. Circular and alternate groupings are diagnostic.", ""]
    for metric in ("original", "circular"):
        value = report[metric]
        lines.extend([f"## {metric}", "",
                      "| model | Full | versus | correct | gains | harms | net | pp | 95% CI | p | Holm |",
                      "|---|---|---|---|---|---|---|---|---|---|---|"])
        group = value["by_group"]["primary"]
        for m, model in enumerate(MODELS):
            scores = value["official"][model]
            for arm in CONTRASTS:
                c = group["comparisons"][arm]
                lines.append(f"| {model} | {scores['Full']['correct']}/{group['n']} | {arm} | "
                             f"{scores[arm]['correct']} | {c['gain'][m]} | {c['harm'][m]} | "
                             f"{c['net'][m]:+d} | {c['pp'][m]:+.4f} | {c['ci95'][m]} | "
                             f"{c['p'][m]:.6g} | {c['holm'][m]:.6g} |")
        lines.extend(["", "### Full minus M after omitting one entire group", "",
                      "| model | grouping | groups | minimum net | maximum net | omissions erasing gain |",
                      "|---|---|---|---|---|---|"])
        for model in MODELS:
            for k, v in value["full_minus_m"][model]["leave_one_out"].items():
                erase = v["erase_gain"] if v["erase_gain"] is not None else "n/a"
                lines.append(f"| {model} | {k} | {v['units']} | {v['low']} | {v['high']} | {erase} |")
        lines.append("")
    return "\n".join(lines)


def main(base, prior, run, check, pin, out):
    rows, stamp = snapshot("full", base, run)
    receipt = json.loads(pinned(check / "receipt.json", pin))
    require(stamp == receipt["snapshot"], "receipt does not belong to this job")
    files, summary = panels(check / "replay", rows, "full", stamp["stages"]["review"])
    require(receipt["limits"] == limits(rows, files), "receipt bounds")
    labels = strata(rows, prior)
    out.mkdir()
    refs, ref_pin = reference()
    report, traces = calculate(rows, files, labels, refs)
    report.update(costs=dict(models=summary["models"], tools=summary["tools"]),
                  receipt=pin, reference=ref_pin, code=digest(Path(__file__)))
    dump(out / "results.json", report)
    dump(out / "traces.json", traces)
    (out / "summary.md").write_text(render(report))
    dump(out / "seal.json", {p.name: digest(p) for p in out.iterdir()})
    print("MirrorQA paired results", out / "summary.md", digest(out / "seal.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "prior", "run", "check"):
        p.add_argument(name, type=Path)
    p.add_argument("pin")
    p.add_argument("out", type=Path)
    main(**vars(p.parse_args()))
