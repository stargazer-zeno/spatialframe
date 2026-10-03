import random
from collections import defaultdict

from .semantics import canonical, gold_relation
from .annotations import index_unique


def bootstrap(groups, seed=20260920, n=2000):
    values = list(groups.values())
    if not values:
        return None
    rng = random.Random(seed)
    means = []
    for _ in range(n):
        drawn = [values[rng.randrange(len(values))] for _ in values]
        means.append(sum(sum(v) for v in drawn) / sum(len(v) for v in drawn))
    means.sort()
    return [means[int(n*.025)], means[min(n-1, int(n*.975))]]


def evaluate(gold, predictions, seed=20260920):
    truth, pred = index_unique(gold), index_unique(predictions)
    extra = set(pred) - set(truth)
    if extra:
        raise ValueError(f"unexpected prediction IDs: {sorted(extra)[:3]}")
    groups, classes, families, pairs = (defaultdict(list) for _ in range(4))
    abstained, missing, malformed, answered_correct = 0, 0, 0, 0
    for sid, row in truth.items():
        p = pred.get(sid)
        missing += p is None
        relation = None
        if p is not None and str(p.get("reason") or "").startswith(("invalid_response:", "projection_failure:")):
            malformed += 1
        elif p is not None:
            try:
                relation = canonical(p.get("semantic_answer"))
            except ValueError:
                malformed += 1
        answer = gold_relation(row)
        correct = int(relation == answer)
        if relation == "unknown":
            abstained += 1
        if relation is not None and relation != "unknown":
            answered_correct += correct
        groups[row.get("source_group", sid)].append(correct)
        classes[answer].append(correct)
        families[row.get("family", "unspecified")].append(correct)
        if row.get("pair_id"):
            pairs[row["pair_id"]].append((row.get("frame"), correct, row.get("source_group", sid)))
    pair_groups = defaultdict(list)
    for key, members in pairs.items():
        if len(members) != 2 or {m[0] for m in members} != {"body", "screen"} or len({m[2] for m in members}) != 1:
            raise ValueError(f"invalid body/screen pair: {key}")
        pair_groups[members[0][2]].append(int(all(m[1] for m in members)))
    total = len(truth)
    if total == 0:
        raise ValueError("empty gold set")
    accuracy = sum(sum(x) for x in groups.values()) / total
    covered = total - missing - malformed - abstained
    return {"n": total, "accuracy": accuracy, "accuracy_ci95": bootstrap(groups, seed),
        "bootstrap_unit": "source_group", "class_recall": {k: sum(v)/len(v) for k,v in classes.items()},
        "family_accuracy": {k: sum(v)/len(v) for k,v in families.items()},
        "family_macro_accuracy": sum(sum(v)/len(v) for v in families.values())/len(families),
        "pair_n": len(pairs), "pair_accuracy": sum(sum(v) for v in pair_groups.values())/len(pairs) if pairs else None,
        "pair_ci95": bootstrap(pair_groups, seed), "missing": missing, "malformed": malformed,
        "abstained": abstained, "coverage": covered/total,
        "selective_accuracy": answered_correct/covered if covered else None}


def compare(gold, before, after):
    a, b = index_unique(before), index_unique(after)
    def good(row, prediction):
        try:
            return canonical(prediction.get("semantic_answer")) == gold_relation(row)
        except ValueError:
            return False
    changes = defaultdict(int)
    for row in gold:
        sid = row["sample_id"]
        if sid not in a or sid not in b:
            raise ValueError("paired comparison requires complete predictions")
        changes[(good(row, a[sid]), good(row, b[sid]))] += 1
    wrong = changes[(False, False)] + changes[(False, True)]
    right = changes[(True, False)] + changes[(True, True)]
    return {"n": len(gold), "wrong_to_right": changes[(False, True)], "right_to_wrong": changes[(True, False)],
        "correction_rate": changes[(False, True)]/wrong if wrong else None,
        "harm_rate": changes[(True, False)]/right if right else None}
