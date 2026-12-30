"""Score the frozen MQ166 methods on the original 609 training rows.

python -B scripts/mq166_score.py RUNS BLIND PIN REFERENCE REF_PIN NEW.json
Output aggregate counts only. Inputs and QA outcomes remain local.
"""
import argparse
from pathlib import Path
import numpy as np
from mq8_data import digest, dump
from mq77_inputs import MODELS
from mq77_policy import require
from mq101_audit import answers
from mq150_data import run, same, array
from mq158_score import Interval, REPS
from mq166_lock import frozen
from mq166_reference import reference
from mq166_policy import DRAWS, SIM, STATIC, SEED

PARTS = ("hand", "foot", "leg")
METHODS = STATIC+("supervised",)


def sections(z):
    branch = z["branch"]
    use = z["test"]
    masks = dict(total=np.ones(len(use), bool), branch=branch, conflict=use)
    for part in PARTS:
        mask = z["part"] == part
        masks.update({part: mask, "branch_"+part: mask & branch, "conflict_"+part: mask & use})
    for name, h in (("negative", -1), ("positive", 1)):
        mask = z["h"] == h
        masks["order_"+name] = branch & mask
        masks["hand_"+name] = branch & mask & (z["part"] == "hand")
    masks.update({"fold_"+str(i): use & (z["fold"] == i) for i in range(4)})
    return masks


def compare(pred, base, y):
    hit, old = pred == y, base == y
    return dict(n=len(y), correct=int(sum(hit)), missing=int(sum(pred == 0)),
                changed=int(sum(pred != base)), fixed=int(sum(hit & ~old)),
                harmed=int(sum(old & ~hit)), net=int(sum(hit)-sum(old)))


def net_distribution(v):
    return dict(mean=float(v.mean()), sd=float(v.std()), interval=np.percentile(v, [2.5, 97.5]).tolist())


def nulls(z, votes, sims, y, sections):
    use = z["test"]
    delta = (z["d"] == y).astype(int)-(z["base"] == y).astype(int)
    same(abs(delta[use]), np.ones(sum(use), int))
    take = votes["weak"] != z["base"]
    prob = np.zeros(len(y))
    for f in range(4):
        rows = use & (z["fold"] == f)
        k = int(sum(take[rows]))
        require((sims["uniform"][:, rows].sum(1) == k).all(), "random quota")
        prob[rows] = k/sum(rows)
    records = {}
    for k in SIM:
        changes = sims[k]
        require(changes.shape == (DRAWS, len(y)) and changes.dtype == bool and
                not changes[:, ~use].any(), "unexpected actions")
        n = changes[:, use].sum(1)
        net = changes[:, use] @ delta[use]
        report = dict(net=net_distribution(net), changes=net_distribution(n),
                      fixed=float(np.mean((n+net)/2)), harmed=float(np.mean((n-net)/2)),
                      at_least=float(np.mean(net >= int(take @ delta))),
                      by_part={p: float(np.mean(changes[:, mask] @ delta[mask])) for p, mask in sections.items()
                               if p in PARTS})
        if k == "uniform":
            report["exact"] = float(prob @ delta)
            same(changes[0], votes["random"] != z["base"])
        records[k] = report
    return records


def measure(z, y):
    out = {}
    use = z["teach"]
    for name, mask in dict(all=use, geometry=use & (z["kind"] == "geometry"),
                           depth=use & (z["kind"] == "depth")).items():
        out[name] = dict(n=int(sum(mask)), tool=int(sum(z["tool"][mask] == y[mask])),
                         direct=int(sum(z["d"][mask] == y[mask])),
                         indicated=int(sum(z["tool"][mask] == z["d"][mask])))
    return out


def analyze(z, votes, sims, y):
    base, weak = votes["Full"], votes["weak"]
    same(z["base"], base)
    require(set(votes) == set(METHODS) and np.isin(list(votes.values()), [-1, 1]).all(),
            "incomplete predictions")
    masks = sections(z)
    stats = {}
    for key, use in masks.items():
        stats[key] = {k: compare(v[use], base[use], y[use]) for k, v in votes.items()}
        if key in ("total", "branch", "conflict"):
            ci = Interval(z["group"][use])
            for k, v in votes.items():
                hit = v[use] == y[use]
                stats[key][k].update(vs_base=ci.compare(hit, base[use] == y[use]),
                                     weak_minus=ci.compare(weak[use] == y[use], hit))
    null = nulls(z, votes, sims, y, masks)
    others = ["Full", "all", "larger", "prior", "quota"]
    gain = stats["total"]["weak"]["net"]
    passed = (gain > max(stats["total"][k]["net"] for k in others) and
              gain > null["uniform"]["exact"] and gain > null["shuffle"]["net"]["mean"])
    return dict(sections=stats, simulations=null, teacher=measure(z, y), numeric_screen=bool(passed))


def shared(banks, preds, y):
    m, n = MODELS
    a, b = banks[m], banks[n]
    same(a["branch"], b["branch"])
    masks = dict(total=np.ones(len(y), bool), branch=a["branch"],
                 intersection=a["test"] & b["test"], union=a["test"] | b["test"])
    masks.update({p: a["part"] == p for p in PARTS})
    result = {}
    for tag, use in masks.items():
        counts = {key: int(sum(use & (preds[m][key] != y) & (preds[n][key] != y)))
                  for key in METHODS}
        result[tag] = dict(n=int(sum(use)), common_wrong=counts)
    return result


def score(root, folder, pin, ref, ref_pin, out):
    info = frozen(folder, pin)
    reference(ref, ref_pin, pin)
    banks, preds = {}, {}
    for m in MODELS:
        banks[m] = array(folder/(m+".npz"))
        preds[m] = array(folder/(m+"_votes.npz"))
        preds[m]["supervised"] = array(ref/(m+".npz"))["votes"]
    a, b = [banks[m] for m in MODELS]
    for k in ("sha", "ids", "group", "source", "part", "h", "kind"):
        same(a[k], b[k])
    y, photos = answers(run(root, "16_body"), a["ids"])
    require(photos == set(a["sha"]) and len(photos) == 609, "response alignment")
    result = {}
    for m in MODELS:
        z = banks[m]
        sims = array(folder/(m+"_sim.npz"))
        item = analyze(z, preds[m], sims, y)
        totals = item["sections"]["total"]
        same([totals[k]["changed"] for k in STATIC], [info[m]["changes"][k] for k in STATIC])
        require(totals["Full"]["correct"] == {"q4": 483, "q8": 488}[m], "historical score")
        result[m] = item
        print(m, "609 correct", {k: v["correct"] for k, v in totals.items()})
        print(m, "weak", totals["weak"]["vs_base"])
        print(m, "null net", {k: v["net"]["mean"] for k, v in item["simulations"].items()})
    common = shared(banks, preds, y)
    print("both wrong", common["total"])
    dump(out, dict(blind=pin, reference=ref_pin, scorer=digest(Path(__file__)), seed=SEED,
                   repetitions=REPS, draws=DRAWS, models=result, shared=common, evidence_verified=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("pin")
    parser.add_argument("ref", type=Path)
    parser.add_argument("ref_pin")
    parser.add_argument("out", type=Path)
    score(**vars(parser.parse_args()))
