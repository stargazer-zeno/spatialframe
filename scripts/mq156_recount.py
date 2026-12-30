"""Recount MQ38 candidate order directly in each holder's own coordinate record.

python -B -I scripts/mq156_recount.py MQ38_RUN AUDIT NEW_JSON
Post-hoc selection diagnostic. Excluded rows do not have verified identity.
"""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path


def load(path, expected):
    payload = path.read_bytes()
    if sha256(payload).hexdigest() != expected:
        raise ValueError("unexpected "+path.name)
    return json.loads(payload)


def center2(row, field):
    x, y, u, v = row[field]
    return (x+u, y+v)


def check(a, b):
    p, q = center2(a, "box"), center2(b, "box")
    x, y = center2(a, "obj"), center2(b, "obj")
    rank = (p[0]-q[0])*(x[0]-y[0])
    horizontal = "direct" if rank > 0 else "reverse" if rank < 0 else "tie"
    def d2(s, t):
        return (s[0]-t[0])**2+(s[1]-t[1])**2
    margin = d2(p, y)-d2(p, x), d2(q, x)-d2(q, y)
    return horizontal, min(margin) > 0


def summary(rows):
    return dict(pairs=len(rows), photos=len({r[0] for r in rows}),
                order=Counter(r[1] for r in rows),
                not_both_nearest=sum(not r[2] for r in rows),
                both_disagree=sum(r[1] != "direct" and not r[2] for r in rows),
                both_disagree_photos=len({r[0] for r in rows if r[1] != "direct" and not r[2]}))


def run(prior, audit, out):
    rows = load(prior/"main_rows.json", "470600106a077ec4596ada4898a4399ee6be7033d34a58f258540096d5dcab37")
    audited = load(audit/"main_audit.json", "f446d338caf35ebb867ab8c52269138019804a1eb68443a1a1aa213cce01303c")
    groups, valid = defaultdict(list), {}
    for r in rows:
        groups[r["photo"], tuple(r["size"]), r["name"]].append(r)
    for item in audited:
        photo, size, noun, pair = item["identity"]
        key = (photo, tuple(size), noun), tuple((person, tuple(obj), side) for person, obj, side in pair)
        if key in valid:
            raise ValueError("duplicate strict identity")
        valid[key] = item["result"]
    pairs = []
    for group, members in groups.items():
        for a, b in combinations(members, 2):
            if a["person"] == b["person"] or a["box"] == b["box"]:
                continue
            key = group, tuple(sorted((r["person"], tuple(r["obj"]), r["side"]) for r in (a, b)))
            same = a["side"] == b["side"]
            order, nearest = check(a, b)
            matched = key in valid
            if matched:
                original = valid.pop(key)
                if (order != original["order"] or same != (original["side"] == "same")
                        or nearest != (original["methods"]["nearest"] == "correct")):
                    raise ValueError("raw vs sorted-box result")
            pairs.append((group[0], order, nearest, matched, same))
    if valid or len(pairs) != 88:
        raise ValueError("incomplete recount")
    results = {}
    for key, keep in (("before", None), ("strict", True), ("excluded", False)):
        sub = [r for r in pairs if keep is None or r[3] == keep]
        results[key] = dict(all=summary(sub), same=summary([r for r in sub if r[4]]))
    with out.open("x") as handle:
        json.dump(results, handle, indent=2, sort_keys=True)
        handle.write("\n")
    print("recount matched", len(audited))
    for k in results:
        print(k, results[k]["same"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in "prior audit out".split():
        cli.add_argument(k, type=Path)
    run(**vars(cli.parse_args()))
