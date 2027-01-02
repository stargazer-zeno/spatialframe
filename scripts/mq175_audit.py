"""Reconstruct MQ175 schedules and costs, then optionally recount scored totals.

python -B scripts/mq175_audit.py RUNS RUN BLIND_PIN NEW_JSON [--score SCORE_PIN]
Uses the original history and saved Full hit mask. No labels are re-opened.
"""
import argparse
from hashlib import sha256
from itertools import combinations
from pathlib import Path
import numpy as np
from mq8_data import dump
from mq77_inputs import load, seal
from mq77_policy import require
from mq138_audit import account, coefficient_tail
from mq138_lock import REF, TABLE, early
from mq150_data import run, same, sealed, MIRROR
from mq175_lock import frozen
from mq175_score import scoring_code


def decide(votes):
    # Sorting the three symbols handles both a lone affirmative and two ties.
    low, mid, high = np.moveaxis(np.sort(votes, axis=-1), -1, 0)
    return np.where((mid == high) | (mid == low), mid, 0)


def schedule(name, enabled, key):
    if name == "Full":
        return [[0, 0, 0]]
    s, k = name.split("_")
    names = ["Full", "D", "L", "X"]
    if s == "raw":
        return [[names.index(k)]*3]
    code = names.index(s)
    n = 6 if k in ("same", "mixed") else 3 if k.startswith(("sync", "stagger")) else 1
    rows = [[0]*3 for _ in range(n)]
    if enabled:
        if n == 1:
            for i in "012" if k == "all" else k:
                rows[0][int(i)] = code
        elif n == 3:
            h = int(sha256(("20270102/"+key).encode()).hexdigest()[:16], 16)%3
            for j in range(int(k[-1])):
                if k.startswith("sync"):
                    rows[(h+j)%3] = [code]*3
                else:
                    for model in range(3):
                        rows[(h+j+model)%3][model] = code
        else:
            for j, (a, b) in enumerate(combinations(range(3), 2)):
                rows[2*j][a], rows[2*j+1][a] = 1, code
                rows[2*j][b], rows[2*j+1][b] = (code, 1) if k == "mixed" else (1, code)
    return rows


def probe(x, root, raw, pick, answer, fees, skips, book):
    d, paths, votes = sealed(run(root, "138_integrated"), MIRROR)
    bank = early(run(root, "121_body"), REF)
    ix = np.argsort(bank["ids"])
    bank = {k: v[ix] for k, v in bank.items()}
    same(bank["ids"], d["ids"])
    prices = {r["i"]: r for r in load(run(root, "122_lazy")/"tokenwork/table.json", TABLE)["rows"]}
    names = ["Full", "D", "L", "X"]
    charge = []
    for j, name in enumerate(names):
        u = [r["use"] for r in paths[name]]
        tool = [[i["frame"], i["depth"], int(i["detector"] > 0),
                 i["detector"], len(i["boxes"])] for i in u]
        c = account(name, d, bank, prices, [r["kind"] for r in paths[name]], tool)
        same(c, x["price"][:, j])
        charge.append(c)
    same(x["active"], [bool(r["vote"]) for r in paths["Full"]])
    same(d["sha"], x["sha"])
    same(d["group"], x["group"])
    require(set(pick) == set(answer) == set(book["costs"]) == set(fees)
            and len(pick) == 41 and len(skips) == 3, "complete menu")
    raw.update(items=len(d["ids"]), designs=len(pick), panels=0, early_stops={})
    for key in pick:
        z = np.array([schedule(key, use, tag) for use, tag in zip(x["active"], d["sha"])])
        same(z, pick[key])
        a = np.zeros_like(z)
        b = np.zeros(z.shape[:2]+(13,), dtype=int)
        for i, row in enumerate(z):
            for j, codes in enumerate(row):
                for m, src in enumerate(codes):
                    a[i, j, m] = votes[names[src]][i, m]
                    fee = charge[src][i]
                    b[i, j, 2*m:2*m+2] = fee[0], fee[m+1]
                b[i, j, 6:8] = charge[codes[2]][i, 4:6]
                b[i, j, 8:] = charge[codes[0] if key.startswith("raw_") else 0][i, 6:]
        same(a, answer[key])
        same(b, fees[key])
        same(b.sum(0), book["costs"][key]["rounds"])
        same(b.sum((0, 1)), book["costs"][key]["total"])
        raw["panels"] += int(a.size//3)
        if key in skips:
            before = b.sum((0, 1))
            skipped = np.zeros_like(z, dtype=bool)
            for i in np.flatnonzero(x["active"]):
                for j, row in enumerate(z[i]):
                    u, v = np.flatnonzero(row)
                    if a[i, j, u] == votes["Full"][i, u]:
                        skipped[i, j, v] = True
                        a[i, j, v] = 0
                        b[i, j, 2*v:4 if v == 1 else 8] = 0
            same(skipped, skips[key])
            same(decide(a), decide(answer[key]))
            same(before-b.sum((0, 1)), book["early"][key]["saved"])
            same(b.sum((0, 1)), book["early"][key]["after"])
            raw["early_stops"][key] = int(skipped.sum())
    for left, right in matchups():
        same(fees[left].sum(1), fees[right].sum(1))
        same(np.sort(pick[left], 1), np.sort(pick[right], 1))
    support = {}
    for key in ("X", "L"):
        changed = x["votes"][:, 1] != x["votes"][:, names.index(key)]
        possible = x["active"] & (changed.sum(1) >= 2)
        base, alt = [decide(answer[key+"_"+s]) for s in ("same", "mixed")]
        possible_delta = (np.sort(base, 1) != np.sort(alt, 1)).any(1)
        require(not (possible_delta & ~possible).any(), "exchange identity")
        require(not (possible & ~x["paired"]).any(), "unmarked support")
        support[key] = dict(two_changes=int(possible.sum()), changes_votes=int(possible_delta.sum()),
                            groups=len(set(x["group"][possible_delta])))
    raw["support"] = support


def matchups():
    for s in ("X", "D", "L"):
        for k in ("1", "2"):
            yield s+"_stagger"+k, s+"_sync"+k
        if s != "D":
            yield s+"_mixed", s+"_same"


def check_score(parent, pin, path, x, answers, raw):
    meta = seal(path, pin)
    require(meta["code"] == scoring_code() and meta["parent"] == parent, "score binding")
    result = load(path/"results.json")
    hit = np.load(path/"hit.npy", allow_pickle=False)
    a = answers["Full"][:, 0]
    y = np.where(hit[:, 0], a[:, 0], -a[:, 0])
    require((abs(y) == 1).all(), "first model coverage")
    same(hit, a == y[:, None])
    tally = {}
    for key, v in answers.items():
        t = result["totals"][key]
        m = decide(v)
        okay = v == y[:, None, None]
        missing = ~okay.any(2)
        tally[key] = dict(majority=m == y[:, None], missed=missing,
                          wrong=(v == -y[:, None, None]).all(2), undecided=m == 0)
        for k, b in tally[key].items():
            same(t[k], b.sum())
        same(t["correct"], okay.sum((0, 1)))
        same(t["abstain"], (v == 0).sum((0, 1)))
        old = decide(a)[:, None] == y[:, None]
        same(t["fixed"], (tally[key]["majority"] & ~old).sum())
        same(t["harmed"], (~tally[key]["majority"] & old).sum())
    _, ids, sizes = np.unique(x["group"], return_inverse=True, return_counts=True)
    # Same draws, but independently accumulate question weights through group histograms.
    gen = np.random.default_rng(20270102)
    counts = np.array([np.bincount(gen.integers(len(sizes), size=len(sizes)), minlength=len(sizes))
                       for _ in range(10000)], dtype=np.int16)
    n = counts@sizes
    for left, right in matchups():
        for k, new in tally[left].items():
            old = tally[right][k]
            r = result["contrasts"][left][k]
            delta = new.sum(1)-old.sum(1)
            same([r["net"], r["increases"], r["decreases"], r["questions_up"], r["questions_down"]],
                 [delta.sum(), (new > old).sum(), (new < old).sum(), (delta > 0).sum(), (delta < 0).sum()])
            if k in ("majority", "missed"):
                c = np.array([delta[ids == j].sum() for j in range(len(sizes))])
                bound = np.percentile(100*(counts@c)/(n*new.shape[1]), [2.5, 97.5])
                same(r["interval_pp"], bound)
                same(r["p"], coefficient_tail(delta, x["group"]))
                same(r["active"], (c != 0).sum())
    raw.update(recounted=len(tally), paired=8, intervals=16, replicates=10000)


def audit(root, folder, pin, out, score=None):
    x, calls, answers, fees, skips = frozen(folder/"blind", pin)
    raw = {}
    probe(x, root, raw, calls, answers, fees, skips, load(folder/"blind/budget.json"))
    if score is not None:
        check_score(pin, score, folder/"scored", x, answers, raw)
    dump(out, raw)
    print(raw)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("pin")
    parser.add_argument("out", type=Path)
    parser.add_argument("--score")
    audit(**vars(parser.parse_args()))
