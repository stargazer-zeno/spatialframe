"""Coverage, paired image-cluster intervals and gates, called by mq38_run."""
from collections import Counter, defaultdict
import numpy as np

from mq16_fit import require
from mq31_audit import interval
from mq38_rules import RULES, SINGLE


def inventory(rows, key):
    states = Counter(r[key] for r in rows)
    out = {}
    for slot, name in enumerate(SINGLE):
        sub = [r for r in rows if r[key] == name]
        out[name] = dict(n=len(sub), hits=sum(r["side"] == slot for r in sub),
                         other_flags=dict(Counter(str(r["flags"][1-slot]) for r in sub)))
    return dict(counts=dict(states), sides=out)


def group(rows, answers, chosen):
    require(len(rows) == len(answers), "length")
    idx = [i for i, r in enumerate(rows) if chosen(r)]
    if not idx:
        return dict(n=0)
    hits = {k: 0 for k in RULES}
    by_item = defaultdict(Counter)
    changes = {k: defaultdict(list) for k in RULES if k != "edge"}
    for i in idx:
        r, p = rows[i], answers[i]
        gold = r["slot"] if r["keep"] else 1-r["slot"]
        require(set(p) == set(RULES) and all(a in (0, 1) for a in p.values())
                and p["keep"] == r["slot"], "decision")
        by_item[r["name"]]["n"] += 1
        for k, prediction in p.items():
            hits[k] += int(prediction == gold)
            by_item[r["name"]][k] += int(prediction == gold)
            if k in changes:
                changes[k][r["photo"]].append(int(p["edge"] == gold)-int(prediction == gold))
    macro = {k: float(np.mean([v[k]/v["n"] for v in by_item.values()])) for k in RULES}
    comparisons = {}
    for k, photos in changes.items():
        c = Counter(x for v in photos.values() for x in v)
        require(c[1]-c[-1] == hits["edge"]-hits[k], "difference")
        comparisons[k] = dict(saved=c[1], lost=c[-1], delta=(c[1]-c[-1])/len(idx), **interval(photos))
    return dict(n=len(idx), photos=len(changes["keep"]), nouns=len(by_item),
                persons=len({rows[i]["person"] for i in idx}), hits=hits, macro=macro,
                edge_minus=comparisons)


def summarize(rows, single, answers, folds, familiar):
    groups = dict(all=lambda r: True, left=lambda r: r["slot"] == 0, right=lambda r: r["slot"] == 1,
                  one_person=lambda r: r["people"] == 1, multiple=lambda r: r["people"] > 1,
                  familiar=lambda r: r["name"] in familiar)
    stats = {k: group(single, answers, fn) for k, fn in groups.items()}
    main = stats["all"]
    training = {}
    for source in ("single", "masked"):
        values = [f[source] for f in folds.values()]
        size = [x["n"] for x in values]
        rates = [x["positives"]/x["n"] for x in values if x["n"]]
        training[source] = dict(rows=[min(size), max(size)], keep_rate=[min(rates), max(rates)] if rates else [],
                                empty=size.count(0))
    passes = (all(t["ci95"][0] > 0 for t in main["edge_minus"].values()) and
              main["macro"]["edge"] > main["macro"]["keep"] and
              all(stats[s]["n"] and stats[s]["edge_minus"]["keep"]["delta"] > 0 for s in SINGLE))
    return dict(wrist=inventory(rows, "wrist"), proxy=inventory(rows, "state"), groups=stats,
                training=training, supported=bool(passes))
