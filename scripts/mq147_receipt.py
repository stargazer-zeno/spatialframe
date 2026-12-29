"""Replay one sealed MirrorQA delivery on CPU without opening any labels.

python -B scripts/mq147_receipt.py full|smoke BASE ASSETS RUN NEW
Pass the printed receipt digest to the independent scoring entry for full only.
"""
import argparse
from pathlib import Path
import re

from mq8_data import digest, dump, read
from mq77_inputs import seal, load
from mq77_policy import require
from mq139_inventory import pinned
from mq145_pairs import MODELS, LETTERS, validate
from mq146_freeze import PLAN, SIZES, counts, read_roster
import mq146_review as review

PROTOCOL = PLAN.parent.parent / "mq147_scoring/protocol.md"
MANIFEST = "29d41c67120794d27aeb295cd87595dcfd51a28e1b516cfca080bd6998597e23"
STAGES = ("pose", "observed", *MODELS, "review")
PANEL = {"summary.json", *(model + ".json" for model in MODELS)}


def checked_files(folder, pin, expected):
    meta = load(folder / "seal.json")
    require(set(meta["files"]) == set(expected), "incomplete file list")
    require({p.name for p in folder.iterdir()} == set(expected) | {"seal.json"}
            and all(p.is_file() and not p.is_symlink() for p in folder.iterdir()),
            "unexpected delivery files")
    return seal(folder, pin)


def ledger(path, targets):
    """Reproduce all entries including relative paths, count and order."""
    lines = []
    for target in targets:
        name = target.resolve().relative_to(Path.cwd())
        lines.append(f"{digest(target)}  {name}\n")
    require(path.read_text() == "".join(lines), "delivery ledger mismatch")


def snapshot(mode, base, run):
    require(mode in SIZES and run.resolve().name.endswith(f"_mq146_{mode}_gpu"), "run mode")
    require((run / "exit").read_text().strip() == "0", "incomplete or failed job")
    head = (run / "head").read_text().strip()
    log = (run / "run.log").read_text().splitlines()
    require(re.fullmatch("[0-9a-f]{40}", head) and head in log, "job revision")
    ledger(run / "source.sha256", [base / "inputs.sha256", base / "bundle.sha256"])
    ledger(run / "results.sha256", [run / k / "seal.json" for k in STAGES])
    root = base / "inputs"
    pinned(root / "manifest.json", MANIFEST)
    pinned(PLAN.with_name("manifest.json"), MANIFEST)
    pin = load(root / "manifest.json")[mode]["pin"]
    rows = read_roster(root / mode, pin, mode)
    checked_files(root / mode, pin, {"rows.json"})
    files = {"pose": {"config.json", "data.jsonl", "events.jsonl"},
             "observed": {"config.json", "data.jsonl"}, "review": PANEL}
    pins = {k: digest(run / k / "seal.json") for k in STAGES}
    for k in STAGES:
        if k == "observed":
            for i, item in enumerate(read(run / "pose/data.jsonl")):
                if item["depth"]:
                    files[k].add(f"{i}.npy")
        meta = checked_files(run / k, pins[k], files.get(k, {"config.json", "raw.jsonl"}))
        require(meta["sample"] == pin, "wrong input")
    require(meta["mode"] == mode and meta["plan"] == digest(PLAN)
            and meta["code"] == digest(Path(review.__file__))
            and meta["pose"] == pins["pose"] and meta["observed"] == pins["observed"]
            and meta["models"] == {k: pins[k] for k in MODELS}, "review binding")
    summary = run / "review/summary.json"
    require(f"summary {summary.resolve()} {digest(summary)}" in log, "delivery marker")
    evidence = {k: digest(run / k) for k in ("source.sha256", "results.sha256", "run.log", "device")}
    return rows, dict(mode=mode, sample=pin, revision=head, stages=pins, evidence=evidence,
                      protocol=digest(PROTOCOL), code=digest(Path(__file__)))


def panels(folder, rows, mode, pin):
    checked_files(folder, pin, PANEL)
    summary = load(folder / "summary.json")
    require(summary["benchmark"] == "MirrorQA" and summary["mode"] == mode
            and summary["scored"] is False and tuple(summary["policies"]) == review.ARMS
            and set(summary["models"]) == set(MODELS)
            and tuple(summary[k] for k in ("questions", "shifts", "eligible", "four_way_orders"))
            == counts(rows) == SIZES[mode], "panel shape")
    files = {}
    for key in MODELS:
        packet = load(folder / (key + ".json"))
        files[key] = packet["submissions"]
        validate(rows, files[key])
        require(files[key] == review.req.submissions(rows, packet["decisions"]), "decision mismatch")
    return files, summary


def feasible(entries, width):
    """Return the only original option that can score, or None if impossible."""
    choices = {(LETTERS.index(e["prediction"]) + e["shift"]) % width for e in entries
               if e["prediction"]}
    if len(choices) == 1 and all(e["prediction"] for e in entries):
        return choices.pop()
    return None


def limits(rows, files):
    result = {}
    for label in ("original", "circular"):
        result[label] = {}
        for key, model in files.items():
            pos = only_full = only_m = both = 0
            for r in rows:
                width = len(r["options"])
                end = pos + (width if label == "circular" else 1)
                a, b = (feasible(model[arm][label][pos:end], width) for arm in ("Full", "M"))
                if a != b:
                    only_full += int(b is None)
                    only_m += int(a is None)
                    both += int(a is not None and b is not None)
                pos = end
            result[label][key] = dict(only_full=only_full, only_m=only_m, different=both,
                                      low=-only_m-both, high=only_full+both)
    return result


def main(mode, base, assets, run, out):
    rows, before = snapshot(mode, base, run)
    out.mkdir()
    review.main(mode, base, assets, run, out / "replay")
    files, _ = panels(out / "replay", rows, mode, before["stages"]["review"])
    require(snapshot(mode, base, run)[1] == before, "delivery changed during replay")
    receipt = out / "receipt.json"
    dump(receipt, dict(snapshot=before, limits=limits(rows, files)))
    print("Unscored receipt", mode, digest(receipt))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("full", "smoke"))
    for name in ("base", "assets", "run", "out"):
        p.add_argument(name, type=Path)
    main(**vars(p.parse_args()))
