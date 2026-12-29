"""Recover shared-error transitions from the public MQ138 aggregate tables.

python -B paper/human_spatial_v4/decompose.py > NEW_JSON
The three frozen decoders give the same nonblank binary decision on each
override. Outside those rows their predictions are unchanged. See README.md.
"""
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "reports/mq138_integrated"
PINS = {
    "results": "9ce09556d43e35330319ef55fd212640a28e26492ba1bf36bb8f00ad1a98d55c",
    "check": "96c97281287802c777fa30fc66cd6f0f4af3938bfebb24781681f253fed5e709",
}
BRANCHES = {"local": "no_G", "projection": "no_E", "supplement": "no_S"}


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def read(name):
    raw = (ROOT / (name + ".json")).read_bytes()
    check(sha256(raw).hexdigest() == PINS[name], "unexpected MQ138 " + name)
    return json.loads(raw)


def histogram(n, counts):
    """Recover the number of questions answered correctly by k of three."""
    hits = counts["correct"]
    check(len(hits) == 3 and all(0 <= x <= n for x in hits), "model totals")
    zero, three = counts["none"], counts["all"]
    mixed = n - zero - three
    two = sum(hits) - 3 * three - mixed
    h = [zero, mixed - two, two, three]
    check(min(h) >= 0 and three <= min(hits) <= max(hits) <= n - zero, "inconsistent counts")
    return h


def flows(before, after, n, correct, repaired, new):
    """All feasible 4 x 2 tables, indexed by [old hit count][new 0 or 3]."""
    check(sum(before) == sum(after) >= n >= correct >= 0, "inconsistent sample")
    final = [n - correct, 0, 0, correct]
    active = [x - y + z for x, y, z in zip(before, after, final, strict=True)]
    check(min(active) >= 0 and all(a <= b for a, b in zip(active, before, strict=True)),
          "unaffected rows differ")
    check(0 <= repaired <= active[0] and 0 <= new <= n - correct and
          active[0] - repaired + new == n - correct, "shared misses")
    for one in range(min(new, active[1]) + 1):
        for two in range(min(new - one, active[2]) + 1):
            three = new - one - two
            if three <= active[3]:
                fail = [active[0] - repaired, one, two, three]
                yield [[x, a - x] for x, a in zip(fail, active, strict=True)]


def change_counts(matrix):
    """For binary responses without blanks, count changes to 0, 1, 2 or 3 outputs."""
    return [matrix[k][0] + matrix[3-k][1] for k in range(4)]


def verify_counts(matrix, gains, harms):
    fixed = sum((3-i)*row[1] for i, row in enumerate(matrix))
    lost = sum(i*row[0] for i, row in enumerate(matrix))
    check((fixed, lost) == (sum(gains), sum(harms)), "repair counts")


def branches(sub, audit, h, matrix):
    """Each drop arm reverts precisely that branch to M. No other changes."""
    misses = audit["shared_failures"]["M"]
    parts = {}
    for name, drop in BRANCHES.items():
        v = sub[name]
        net = [a - b for a, b in zip(v["after"], v["baseline"], strict=True)]
        # Every changed, answered binary response is a gain or a harm.
        twice = [c - d for c, d in zip(v["changed"], net, strict=True)]
        check(all(x >= 0 and x % 2 == 0 for x in twice), "binary change")
        harms = sum(twice) // 2
        possible = flows(h[drop], h["Full"], v["n"], v["after"][0],
                         misses["repaired"].get(name, 0), misses["new"].get(name, 0))
        candidates = [m for m in possible if sum(i*row[0] for i, row in enumerate(m)) == harms]
        check(len(candidates) == 1, "ambiguous branch " + name)
        parts[name] = candidates[0]
        verify_counts(parts[name], [sum(net) + harms], [harms])
    check(all(sum(t[i][j] for t in parts.values()) == matrix[i][j]
              for i in range(4) for j in range(2)), "branch sum")
    return parts


def derive():
    report, audit = read("results"), read("check")
    data = report["single"]["all"]
    scores = data["scores"]
    h = {arm: histogram(data["n"], values) for arm, values in scores.items()}
    versus = data["versus"]["M"]
    n = audit["active"]
    check(audit["outside_changes"] == 0 and scores["M"]["unanswered"] ==
          scores["Full"]["unanswered"], "fallback or blanks")
    sub = report["interventions"]
    check(sum(v["n"] for v in sub.values()) == n and
          all(len(set(v["after"])) == 1 for v in sub.values()), "branch totals")
    correct = sum(v["after"][0] for v in sub.values())
    possible = flows(h["M"], h["Full"], n, correct,
                     versus["fixed_misses"], versus["new_misses"])
    matching = [m for m in possible
                if sum(change_counts(m)[1:]) == audit["changed_images"]
                and sum(i*row[0] for i, row in enumerate(m)) == sum(versus["harm"])]
    check(len(matching) == 1, "aggregate transition is not identified")
    matrix = matching[0]
    verify_counts(matrix, versus["gain"], versus["harm"])
    return dict(source=PINS, questions=data["n"], histograms=h, overrides=n,
                correct_after=correct, rows_before=[0, 1, 2, 3], columns_after=[0, 3],
                transitions=matrix, changes=change_counts(matrix),
                by_branch=branches(sub, audit, h, matrix))


if __name__ == "__main__":
    print(json.dumps(derive(), indent=2, sort_keys=True))
