"""MQ156 training-only linkage and all-pair sensitivity calculations for mq156_audit.

No model inputs are generated here. The second, exploratory denominator is a
census of MQ38 rows before imposing the historical first-pair choice.
"""
from collections import Counter, defaultdict
from itertools import combinations

from mq23_join import valid
from mq32_hake import examples, family
from mq32_subject import intersect
from mq77_policy import require
from mq154_pairs import eligibility
from mq156_geometry import RULES, assess, geometry


def keys(view, targets):
    group = view["file"], tuple(view["size"]), view["noun"]
    links = tuple(sorted((tuple(p), tuple(b)) for p, b in zip(view["people"], targets, strict=True)))
    return group, links


def index(rows):
    lookup = defaultdict(list)
    by_name = defaultdict(list)
    for r in rows:
        require(r["side"] in (0, 1) and len(r["hands"]) == 2, "MQ38 schema")
        group = r["photo"], tuple(r["size"]), r["name"]
        lookup[group, tuple(r["box"]), tuple(r["obj"])].append(r)
        by_name[group].append(r)
    return lookup, by_name


def proxy(rows):
    n = sum(bool(r) for r in rows)
    info = dict(available=n, side="missing", target_points=False, four_points=False)
    if n < 2:
        return info
    if any(len(r) != 1 for r in rows) or rows[0][0]["person"] == rows[1][0]["person"]:
        info["side"] = "ambiguous"
        return info
    a, b = rows[0][0], rows[1][0]
    info.update(side="same" if a["side"] == b["side"] else "different",
                target_points=all(r["hands"][r["side"]] is not None for r in (a, b)),
                four_points=all(r["state"] == "both" for r in (a, b)))
    require(not info["four_points"] or info["target_points"], "point coverage")
    return info


def counted(rows):
    return dict(pairs=len(rows), photos=len({r["file"] for r in rows}))


def limits(n):
    # Smallest possible two-sided exact sign-test p if every change is a gain.
    return min(1., 2.**(1-n))


def describe(rows):
    result = counted(rows)
    methods = {k: Counter(r["methods"][k] for r in rows) for k in RULES}
    result.update(methods=methods, nouns=Counter(r["noun"] for r in rows),
                  order=Counter(r["order"] for r in rows))
    for label in ("conflict", "hard", "missed_by_all", "target_points", "four_points"):
        result[label] = counted([r for r in rows if r[label]])
    result["horizontal_miss"] = counted([r for r in rows if r["order"] != "direct"])
    result["hard_with_four_points"] = counted([r for r in rows if r["hard"] and r["four_points"]])
    result["min_p_horizontal"] = limits(result["horizontal_miss"]["photos"])
    return result


def sections(rows):
    return dict(all=describe(rows), dual=describe([r for r in rows if r["side"] in ("same", "different")]),
                same=describe([r for r in rows if r["side"] == "same"]),
                different=describe([r for r in rows if r["side"] == "different"]),
                coverage=Counter(str(r["available"]) for r in rows),
                proxy=Counter(r["side"] for r in rows))


def check_group(group, raw, people, hoi, offset):
    name, size, noun = group
    def convert(box):
        x, y, u, v = box
        return x-offset, y-offset, u, v
    records = set()
    for row in raw[name]["labels"]:
        n, v = hoi[row["hoi_id"]]
        if n == noun and family(n, v) == "held":
            require((row["width"], row["height"]) == size, "mixed image sizes")
            records.add((convert(row["human_bbox"]), convert(row["object_bbox"])))
    require(records, "missing source relations")
    return eligibility(sorted(records), size, people.get((name, size), []))


def filter_pair(a, b, linked, reason):
    if a["person"] == b["person"] or a["box"] == b["box"]:
        return "same_person"
    if not all(valid(r[key], *r["size"]) for r in (a, b) for key in ("box", "obj")):
        return "invalid"
    if intersect(a["obj"], b["obj"]):
        return "intersecting"
    if reason != "eligible":
        return reason
    if any((tuple(r["box"]), tuple(r["obj"])) not in linked for r in (a, b)):
        return "not_linked"
    return "strict"


def normalized_id(a, b, offset):
    def original(r):
        x, y, w, h = r["obj"]
        return r["person"], (x+offset, y+offset, w, h), r["side"]
    return a["photo"], tuple(a["size"]), a["name"], tuple(sorted((original(a), original(b))))


def enumerate_pairs(data, rows, offset, primary):
    people, hoi, raw = data
    _, groups = index(rows)
    usable = defaultdict(set)
    for kind, noun, photo, size, obj, _, actor in examples(data, offset, defaultdict(Counter)):
        if kind == "held":
            usable[photo, size, noun].add((actor, obj))
    eligible, raw_pairs, identified = [], [], {}
    reasons = Counter()
    group_n = 0
    first = set()
    for group, members in groups.items():
        if len(members) < 2:
            continue
        photo, size, noun = group
        group_n += 1
        reason = check_group(group, raw, people, hoi, offset)
        for a, b in combinations(members, 2):
            why = filter_pair(a, b, usable[group], reason)
            reasons[why] += 1
            raw_pairs.append(dict(file=photo, same=a["side"] == b["side"],
                                  distinct=why != "same_person", reason=why))
            if why != "strict":
                continue
            links = tuple(sorted((tuple(r["box"]), tuple(r["obj"])) for r in (a, b)))
            actors, targets = map(list, zip(*links))
            objects = sorted(targets)
            outcomes = assess(actors, objects, geometry(actors, objects, size), targets)
            known = (group, links) in primary if not offset else None
            if known:
                first.add((group, links))
            identity = normalized_id(a, b, offset)
            item = dict(file=photo, noun=noun, first=known, **proxy([[a], [b]]), **outcomes)
            require(identity not in identified, "duplicate interaction")
            identified[identity] = item
            eligible.append(item)
    if not offset:
        require(first == primary, "missed a primary dual pair")
    summary = dict(rows=len(rows), files=len({r["photo"] for r in rows}),
                   multi_name_groups=group_n, raw=counted(raw_pairs), reasons=reasons,
                   distinct=counted([r for r in raw_pairs if r["distinct"]]),
                   raw_same=counted([r for r in raw_pairs if r["distinct"] and r["same"]]),
                   strict=sections(eligible))
    if not offset:
        extra = [r for r in eligible if not r["first"]]
        summary.update(outside_first=sections(extra),
                       extra_dual_photos=len({r["file"] for r in extra}-{k[0][0] for k in primary}),
                       extra_same_photos=len({r["file"] for r in extra if r["side"] == "same"}-
                                             {r["file"] for r in eligible if r["side"] == "same" and r["first"]}))
    return summary, identified


def sensitivity(base, variant):
    shared = base.keys() & variant.keys()
    out = dict(shared=len(shared), removed=len(base)-len(shared), added=len(variant)-len(shared))
    for k in ("order", "hard", "missed_by_all", "conflict"):
        out[k+"_changed"] = sum(base[i][k] != variant[i][k] for i in shared)
    return out
