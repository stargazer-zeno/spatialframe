"""Score two frozen MQ106 mask panels. Never choose a mask with a reference label.

python -B scripts/mq106_score.py hico BLIND PIN MQ90 NEW_JSON
python -B scripts/mq106_score.py visor BLIND PIN MQ88 MQ89 MQ105 NEW_JSON
Preserves missing frames / failed detector routes in the original denominators.
"""
import argparse
from pathlib import Path

import numpy as np

from mq8_data import digest, dump
from mq77_inputs import load, seal
from mq77_policy import require
from mq89_extract import archive, recover
from mq89_geometry import HUMAN
from mq89_stats import answers, compare
from mq90_score import paired, LOCKED
from mq90_auto import LABELS
from mq106_inputs import PAIR, DINO, SEED, stamp
import mq106_read as reader

OBS = "d29efbdec277faa9ba0c3ed67806e7f717604595dfb45ba6716d2031bafc259f"
PROMPTS = "975cbf877229cd0dad38aca88e4df349168f36161c1dc687d83bccb511dc8f26"


def locked(blind, pin, name):
    meta = seal(blind, pin)
    require(meta["kind"] == name and meta["reader"] == digest(Path(reader.__file__))
            and all(meta[k] == v for k, v in stamp().items()), "frozen design")
    decisions = load(blind/"votes.json")
    require(len(decisions) == len({v["sha"] for v in decisions}) == meta["stats"]["images"],
            "duplicate decisions")
    return decisions, dict(seal=pin, coverage=meta["coverage"], capture=meta["stats"],
                           protocol=meta["plan"], seed=SEED, code=digest(Path(__file__)))


def holder_panel(rows, y, pred):
    groups = [r["name"] for r in rows]
    counts = {k: int(sum(y == v)) for k, v in pred.items()}
    comparisons = {}
    for a, b in (("S", "O"), ("S", "B"), ("S", "R"), ("S", "V"), ("S", "L"),
                 ("tip_S", "S"), ("tip_S", "tip_B"), ("tip_S", "tip_R"), ("tip_B", "B")):
        comparisons[a+"-"+b] = paired(pred[a], pred[b], y, groups)
    return dict(n=len(y), nouns=len(set(groups)), hits=counts, changes=comparisons)


def hico(blind, pin, previous, out):
    decisions, report = locked(blind, pin, "hico")
    seal(previous/"locked", LOCKED)
    seal(previous/"replay", DINO)
    rows = load(previous/"locked/decisions.json")
    det = load(previous/"replay/decisions.json")
    use = {v["i"]: v for v in decisions}
    require(len(rows) == len(det) == 422 and len(use) == 244, "population")
    for i, (r, d) in enumerate(zip(rows, det)):
        require(r["sha"] == d["sha"] and r["state"] == d["state"] and
                (i in use) == bool(d["state"] == 3 and d["top"] is not None), "route")
        if i in use:
            require(use[i]["sha"] == r["sha"] and use[i]["votes"]["O"] == d["S"], "base")
    paths = {}
    names = tuple(decisions[0]["votes"])
    for key in ("q4", "q8"):
        l = np.array([r[key]["L"] for r in rows])
        paths[key] = dict(L=l)
        for name in names:
            paths[key][name] = np.array([use[i]["votes"][name] if i in use else v
                                         for i, v in enumerate(l)])
    truth = load(previous/"corrected/labels.json", LABELS)
    y = np.asarray([d["y"] for d in truth])
    require(len(y) == 422 and np.isin(y, [-1, 1]).all(), "label domain")
    results = {}
    for panel in ("source", "transfer", "crossed", "all", "active", "tips"):
        take = np.asarray([panel in (r["panel"], "all") or
                          (i in use and (panel == "active" or (panel == "tips" and use[i]["tips"])))
                          for i, r in enumerate(rows)])
        subset = [r for r, selected in zip(rows, take) if selected]
        result = dict(applied=sum(take[list(use)]).item())
        for k, path in paths.items():
            result[k] = holder_panel(subset, y[take], {n: v[take] for n, v in path.items()})
        results[panel] = result
        q = result["q4"]
        print(panel, q["n"], result["applied"], q["hits"], "8B", result["q8"]["hits"])
    require([results["transfer"][k]["hits"]["O"] for k in ("q4", "q8")] == [190, 185],
            "MQ90 replication")
    d = results["transfer"]["q4"]["changes"]
    report["panels"] = results
    report["passes"] = bool(d["S-O"]["net"] >= 8 and d["S-O"]["min_delete_net"] > 0 and
                            results["crossed"]["q4"]["changes"]["S-O"]["net"] >= 0 and
                            d["S-R"]["net"] > 0)
    dump(out, report)


def overlap(rows, pred, units):
    """Report identities of successes only as non-overlapping counts."""
    hits = {arm: {p for p, group in enumerate(units)
                  if all(pred[i, j][arm] == rows[i]["gold"][j] for i, j in group)} for arm in "BSH"}
    b, s, h = (hits[k] for k in "BSH")
    return dict(human_fix=len(h-b), captured=len((h-b) & s), other_sam_fix=len(s-b-h),
                lost_by_sam=len(b-s), shared_error=len(units)-len(b | s | h),
                net_fraction=(len(s)-len(b))/(len(h)-len(b)) if len(h) > len(b) else None)


def contact_metrics(rows, pred, pairs):
    metrics = {}
    for name, units in (("pairs", pairs), ("queries", [(item,) for pair in pairs for item in pair])):
        stats = compare(rows, pred, units, ("SB", "SR", "SV", "HS", "HB", "VB", "RB"), boot=True)
        stats["overlap"] = overlap(rows, pred, units)
        metrics[name] = stats
    return metrics


def visor(blind, pin, previous, archive89, archive105, out):
    decisions, report = locked(blind, pin, "visor")
    auto = {(v["i"], v["j"]): v for v in decisions}
    require(len(auto) == 2*report["coverage"]["present"], "mask order")
    groups = [tuple(tuple(item) for item in pair) for pair in load(archive105/"contact/pairs.json", PAIR)]
    require(len(groups) == 397 and len({q for pair in groups for q in pair}) == 794, "pairs")
    present = [g for g in groups if all(q in auto for q in g)]
    require(len(present)*2 == len(auto), "one-sided availability")
    obs = recover(archive89/"data")
    require(digest(archive89/"data/seal.json") == OBS, "manual representation version")
    pred = {}
    for g in groups:
        for q in g:
            i, j = q
            original = obs[i][j]
            ref = answers(original, HUMAN)
            votes = {k: ref["B"] for k in reader.ARMS}
            if q in auto:
                a = auto[q]
                require(a["den"] == original["den"] and a["fallback"] == original["fallback"]
                        and a["values"][0] == original["values"][0] and a["votes"]["B"] == ref["B"],
                        "drift in target, hands or tie-break")
                votes.update(a["votes"])
            pred[q] = dict(votes, H=ref["H"])
    rows, _, _ = archive(previous)
    report["all"] = contact_metrics(rows, pred, groups)
    report["complete"] = contact_metrics(rows, pred, present)
    before = load(archive105/"contact/contact.json", PROMPTS)["opposite"]["hits"]
    main = report["all"]["pairs"]
    require(all(main["hits"][k] == before[k] for k in ("B", "H")), "MQ105 control discrepancy")
    c = main["changes"]
    report["passes"] = bool(c["S-B"]["ci"][0] > 0 and c["S-B"]["omit"][0] >= 0 and c["S-R"]["net"] > 0)
    for k in ("all", "complete"):
        for level, v in report[k].items():
            print(k, level, v["n"], v["hits"], v["overlap"])
    print("S-B", c["S-B"], "S-R", c["S-R"])
    dump(out, report)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("panel", choices=("visor", "hico"))
    cli.add_argument("blind", type=Path)
    cli.add_argument("pin")
    cli.add_argument("paths", type=Path, nargs="+")
    arg = cli.parse_args()
    (hico if arg.panel == "hico" else visor)(arg.blind, arg.pin, *arg.paths)
