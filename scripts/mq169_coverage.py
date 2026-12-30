"""Measure MQ169 LSP pair coverage and design sensitivity on a sealed projection.

python -B scripts/mq169_coverage.py INDEX.json INDEX_SHA256 ZIP_SHA256 OUTPUT.json
No image, answer, visibility or pose is available here. No prediction or scoring.
"""
import argparse
from collections import Counter
import json
from math import comb
from pathlib import Path
import re
from mq169_source import BILATERAL, JOINTS, TARGET, URL, check, digest, write


def critical(n):
    """Smallest win count in the greater tail of a symmetric two-sided 5% test."""
    tail = 0
    for k in range(n, n//2, -1):
        tail += comb(n, k)
        if 40*tail > (1 << n):
            return None if k == n else k+1
    return None


def sensitivity(n):
    """Exact power under independent binary decisions, one per image."""
    k = critical(n)
    def power(rate):
        if k is None:
            return 0.
        total = sum(comb(n, i)*rate**i*(100-rate)**(n-i)
                    for a in range(n-k+1) for i in (a, n-a))
        return round(total/(100**n), 6)
    return dict(groups=n, critical=k, power={str(p):power(p) for p in (60, 65, 70)})


def pair_type(a, b):
    one = a.split("_", 1)
    two = b.split("_", 1)
    if (len(one) == len(two) == 2 and one[1] == two[1] and
            {one[0], two[0]} == {"left", "right"}):
        return one[1]
    return None


def summarize(rows, names):
    counts, orientations, unique, n_images = (Counter() for _ in range(4))
    duplicates, non_bilateral = 0, 0
    patterns, per_image = Counter(), Counter()
    for _, _, pairs in rows:
        here = Counter()
        seen = set()
        for i, j in pairs:
            check(type(i) is type(j) is int and 0 <= i < 14 and 0 <= j < 14 and i!=j,
                  "invalid pair")
            key = tuple(sorted((i,j)))
            duplicate = key in seen
            duplicates += duplicate
            seen.add(key)
            joint = pair_type(names[i], names[j])
            if joint is None:
                non_bilateral += 1
                continue
            counts[joint] += 1
            orientations[joint] += names[i].startswith("left_")
            unique[joint] += int(not duplicate)
            here[joint] += 1
        for joint in here:
            n_images[joint] += 1
        present = [j for j in TARGET if here[j]]
        n_images["lower"] += int(any(here[j] for j in TARGET[:2]))
        n_images["target"] += int(bool(present))
        patterns["+".join(present) or "none"] += 1
        per_image[str(sum(here[j] for j in TARGET))] += 1
    for c in (counts, unique, orientations):
        c["lower"] = sum(c[j] for j in TARGET[:2])
        c["target"] = sum(c[j] for j in TARGET)
    check(non_bilateral + sum(counts[j] for j in BILATERAL) == len(rows)*5, "partition")
    by = {j:dict(pairs=counts[j], images=n_images[j], distinct=unique[j],
                 left_first=orientations[j], right_first=counts[j]-orientations[j])
          for j in (*BILATERAL, "lower", "target")}
    check(all(by[j]["distinct"] == by[j]["images"] for j in BILATERAL), "dedup")
    return dict(images=len(rows), pairs=len(rows)*5, repeated=duplicates,
                non_bilateral=non_bilateral, groups=by, target_sets=dict(patterns),
                target_count=dict(per_image))


def report(source):
    check(set(source) == {"joints", "records", "meta"}, "schema")
    names, rows, meta = source["joints"], source["records"], source["meta"]
    check(len(names) == 14 and set(names) == JOINTS, "joint names")
    check(len(rows) == 2000 and len({r[0] for r in rows}) == 2000, "image identities")
    for ident, split, pairs in rows:
        check(re.fullmatch("[0-9a-f]{64}", ident) and type(split) is bool and
              len(pairs) == 5, "row shape")
    result = {}
    for key, flag in (("train",True),("test",False),("both",None)):
        use = [r for r in rows if flag is None or r[1] is flag]
        check(len(use) == (2000 if flag is None else 1000), "published split")
        result[key] = summarize(use, names)
    sizes = result["test"]["groups"]
    design = {j:sensitivity(sizes[j]["images"]) for j in (*TARGET, "lower", "target")}
    paired = {}
    for n in (5, 10, 20, 30):
        k = critical(n)
        paired[str(n)] = dict(wins=k, net=(2*k-n if k is not None else None))
    return dict(release=meta, counts=result, design=design, paired=paired)


def main(index, pin, archive, out):
    raw = index.read_bytes()
    check(digest(raw) == pin, "projection checksum")
    source = json.loads(raw)
    check(source["meta"]["archive"] == archive and source["meta"]["source"] == URL,
          "release")
    data = report(source)
    write(out, data)
    for key, v in data["counts"].items():
        print(key, v["images"], v["pairs"], v["repeated"],
              {j:(v["groups"][j]["pairs"], v["groups"][j]["images"])
               for j in (*TARGET,"lower","target")})
    print("design", data["design"])
    print("paired", data["paired"])
    print("digest", digest(out.read_bytes()))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("index", type=Path)
    p.add_argument("pin")
    p.add_argument("archive")
    p.add_argument("out", type=Path)
    args = p.parse_args()
    main(args.index, args.pin, args.archive, args.out)
