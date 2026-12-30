"""Score sealed MQ160 interventions against original training answers only.

python -B scripts/mq160_score.py TRAIN16 FULL PLAN PLAN_PIN Q4 PIN4 Q8 PIN8 OUT
Never use rotated answers. Reports only group-level statistics.
"""
import argparse
import json
from pathlib import Path
import numpy as np

from mq8_data import DATA, read, digest, checked
from mq16_fit import load, require
from mq158_fit import MODELS
from mq158_score import Interval, SEED, REPS
from mq160_plan import select
from mq160_apply import signature
from mq160_decisions import MAIN, sign, summary, variants, permuted


def actions(folder, key, model, job, pin):
    require(digest(folder/"seal.json") == key, "decision seal")
    meta = load(folder/"seal.json")
    require(meta["model"] == model and meta["code"] == signature() and meta["plan"] == pin
            and digest(folder/"actions.npz") == meta["actions"], "decision provenance")
    with np.load(folder/"actions.npz") as z:
        bank = dict(z)
    np.testing.assert_array_equal(bank["ids"], job["ids"])
    require(len(bank["ids"]) == 223 and bank["pool"].sum() == 73, "coverage")
    return meta, bank


def labels(root, ids):
    require(digest(DATA/"manifest.json") == load(root/"plan/seal.json")["manifest"], "annotations")
    p = DATA/"train_gold.jsonl"
    require(digest(p) == load(DATA/"manifest.json")["outputs"][p.name], "original targets")
    choices = {r["id"]: r["answer"] for r in read(p)}
    index = checked(root/"plan", "index.jsonl", "seal.json")
    return np.array([{"A": -1, "B": 1}[choices[index[i]["id"]]] for i in ids])


def counts(current, old, mask):
    d = current[mask].astype(int)-old[mask].astype(int)
    return dict(n=len(d), correct=int(current[mask].sum()), fixed=int((d == 1).sum()),
                harmed=int((d == -1).sum()), net=int(d.sum()))


def contrasts(values, ref, masks, intervals):
    return {name: intervals[name].compare(values[mask], ref[mask]) for name, mask in masks.items()}


def one(meta, bank, truth, groups, part, active, base, job, all_ci):
    np.testing.assert_array_equal(base[active], bank["base"])
    offer = base.copy()
    offer[active] = bank["offer"]
    old = base == truth
    pool = base != offer
    np.testing.assert_array_equal(pool[active], bank["pool"])
    require(np.all(abs(offer[active]) == 1), "missing proposal")
    def lift(x):
        v = np.zeros_like(active)
        v[active] = x
        return v
    donor = np.array(job["donor"])
    marked = np.array([bool(x) for x in job["flags"]])
    masks = dict(total=np.ones_like(active), branch=active, conflict=pool,
                 unmarked=lift(~marked), marked=lift(marked))
    intervals = dict(total=all_ci)
    intervals.update({k: Interval(groups[v]) for k, v in masks.items() if k != "total"})
    sections = dict(masks, **{p: active & (part == p) for p in ("hand", "foot", "leg")})
    flags = {k: int(v.sum()) for k, v in sections.items()}
    results = dict(n=flags, full=int(old.sum()), detail=meta["detail"], drift=meta["drift"],
                   quotas=meta["quotas"], response={}, permutation={})
    for k in MAIN:
        s, r = bank["orig_"+k], bank["turn_"+k]
        results["response"][k] = {
            name: summary(s[mask[active]], r[mask[active]]) for name, mask in sections.items()
            if name != "total" and mask.any()}
    gain = (offer == truth).astype(int)-old.astype(int)
    results["random_net"] = float(gain[active] @ bank["prob"])
    previous = {}
    for kind in ("natural", "forced"):
        methods, hits = {}, {}
        for k in meta["policies"]:
            edits = bank[kind+"_"+k]
            valid = bank["valid_"+k]
            require(not (edits & ~(valid & pool[active])).any(), "scope")
            if kind == "natural":
                np.testing.assert_array_equal(edits, valid & pool[active] & (bank["gate_"+k] > 0))
            else:
                require(int(edits.sum()) == sum(q[1] for q in meta["quotas"]), "quota")
            selected = lift(edits)
            hit = np.where(selected, offer, base) == truth
            np.testing.assert_array_equal(hit != old, selected)
            item = counts(hit, old, masks["total"])
            item.update(switched=int(selected.sum()), unresolved=int((pool[active] & ~valid).sum()),
                        vs_full=all_ci.compare(hit, old))
            item["net_by_group"] = {s: int(gain[selected & m].sum()) for s, m in sections.items()
                                    if s not in ("total", "branch", "conflict")}
            methods[k], hits[k] = item, hit
        diffs = {}
        for name in MAIN:
            for a, b in (("plus", "minus"), ("plus_sign", "minus_sign"), ("plus", "half"),
                         ("plus", "raw"), ("plus", "turn")):
                left, right = name+"_"+a, name+"_"+b
                diffs[left+"-vs-"+right] = contrasts(hits[left], hits[right], masks, intervals)
        for control in ("native_mean", "split2_mean", "axis_X_mean", "confidence", "P_plus"):
            diffs["body_plus-vs-"+control] = contrasts(hits["body_plus"], hits[control],
                                                       masks, intervals)
        if kind == "forced":
            for v in hits.values():
                require(int((v != hits["body_plus"]).sum()) % 2 == 0, "equal quota parity")
        results[kind] = dict(methods=methods, comparisons=diffs)
        previous[kind] = hits
    for name in MAIN:
        for tag in ("raw", "plus", "minus"):
            k = name+"_"+tag
            raw = variants(bank["orig_"+name], bank["turn_"+name])[tag]
            given = permuted(raw, donor)
            donor_mask = lift(donor >= 0)
            intact = previous["natural"][k]
            perturbed = np.where(lift(bank["permuted_"+k]), offer, base) == truth
            require(np.array_equal(intact[~donor_mask], perturbed[~donor_mask]), "unmatched edit")
            block = {}
            for label, mx in (("matched", donor_mask), ("unmarked", donor_mask & ~lift(marked)),
                              ("marked", donor_mask & lift(marked))):
                if not mx.any():
                    continue
                iy = mx[active]
                ci = Interval(groups[mx])
                block[label] = dict(n=int(mx.sum()), conflicts=int((mx & pool).sum()),
                                    support_changed=int((sign(raw[iy]) != sign(given[iy])).sum()),
                                    intact=counts(intact, old, mx), swapped=counts(perturbed, old, mx),
                                    paired=ci.compare(intact[mx], perturbed[mx]))
            results["permutation"][k] = block
    return results, previous


def score(root, full, plan, plan_pin, q4, key4, q8, key8, out):
    job = load(plan)
    require(digest(plan) == plan_pin and job == select(root, full), "panel")
    runs = [actions(folder, key, name, job, plan_pin)
            for (folder, key), name in zip(((q4, key4), (q8, key8)), MODELS, strict=True)]
    for field in ("fit", "prior", "policies"):
        require(runs[0][0][field] == runs[1][0][field], "mixed archive")
    with np.load(full/"mirror.npz") as z:
        ids, part, base, groups = z["ids"], z["part"], z["Full"][:, :2], z["group"]
    active = np.isin(ids, job["ids"])
    np.testing.assert_array_equal(ids[active], job["ids"])
    # First target access is after both model-specific decision seals have been checked.
    truth = labels(root, ids)
    np.testing.assert_array_equal((base == truth[:, None]).sum(0), [483, 488])
    all_ci = Interval(groups)
    results = dict(plan=plan_pin, actions=[key4, key8], prior=runs[0][0]["prior"],
                   fit=runs[0][0]["fit"], groups=all_ci.count, seed=SEED, draws=REPS,
                   models={}, both_wrong={}, active_by_part={})
    for part_name in ("hand", "foot", "leg"):
        mask = part[active] == part_name
        flagged = np.array([bool(x) for x in job["flags"]])
        results["active_by_part"][part_name] = [int((mask & v).sum()) for v in (~flagged, flagged)]
    joint = []
    for i, m in enumerate(MODELS):
        rep, hits = one(*runs[i], truth, groups, part, active, base[:, i], job, all_ci)
        require(int(hits["natural"]["body_raw"].sum()) == (494, 497)[i], "old gate")
        results["models"][m] = rep
        joint.append(hits)
        print(m, "net", {k: v["net"] for k, v in rep["natural"]["methods"].items()})
    for kind in joint[0]:
        results["both_wrong"][kind] = {
            k: int((~v & ~joint[1][kind][k]).sum()) for k, v in joint[0][kind].items()}
    with out.open("x") as file:
        json.dump(results, file, sort_keys=True, allow_nan=False, separators=(",", ":"))
        file.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "full", "plan", "plan_pin", "q4", "key4", "q8", "key8", "out"):
        parser.add_argument(arg, type=str if arg in ("plan_pin", "key4", "key8") else Path)
    score(**vars(parser.parse_args()))
