"""Count same-picture question sets for mq94_support using projected GQA rows.

Call summarize(images, graphs) with all working shards pooled before pairing.
Outputs contain only aggregate counts and operation-family diagnostics.
"""
from collections import Counter, defaultdict, namedtuple
from hashlib import sha256
from itertools import product, combinations
from math import ceil
from statistics import NormalDist

Row = namedtuple("Row", "a b mode family flags forward text template rule")
PANELS = {"XY": ("XY",), "other": ("XZ", "XH", "YZ", "YH"),
          "depth": ("XZ", "YZ"), "interaction": ("XH", "YH")}


def held(image):
    return int.from_bytes(sha256(("mq94/"+image).encode()).digest()[:8], "big") % 10 >= 7


def power(delta=.05, discord=.20):
    n = NormalDist()
    return ceil((n.inv_cdf(.975)*discord**.5+n.inv_cdf(.8)*(discord-delta**2)**.5)**2/delta**2)


def relations(rows):
    group = defaultdict(list)
    for r in rows:
        if r.mode in ("verify", "choose"):
            group[r.a, r.b, r.mode].append(r)
    return group


def pairs(rows, keys):
    for left, right in keys:
        yield from product((r for r in rows if r.family == left),
                           (r for r in rows if r.family == right))


def fit_maps(images, keys):
    known, template = set(), defaultdict(set)
    for im, rows in images.items():
        if not held(im):
            for bucket in relations(rows).values():
                for pair in pairs(bucket, keys):
                    for r in pair:
                        known.add(r.text)
                        template[r.template].add(r.family)
    return known, template


def panel(images, keys):
    known, template = fit_maps(images, keys)
    result = {}
    for split in (False, True):
        totals = Counter()
        for im, rows in images.items():
            if held(im) != split:
                continue
            c = Counter()
            for (_, _, mode), bucket in relations(rows).items():
                combos = list(pairs(bucket, keys))
                if not combos:
                    continue
                c["groups"] += 1
                c[mode+"_groups"] += 1
                for u, v in combos:
                    c["pairs"] += 1
                    c["rule"] += int(u.family == u.rule and v.family == v.rule)
                    c["same_order"] += int(u.forward == v.forward)
                    c["distinct_questions"] += int(u.text != v.text)
                    c["unique"] += int(bool(u.flags & 2))
                    c["valid"] += int(bool(u.flags & 1))
                    c["strict"] += int(u.flags & 15 == 15)
                    c["opposed"] += int(u.flags == 31)
                    c["axis_order_strict"] += int(u.flags & 15 == 15 and u.forward == v.forward)
                    if split:
                        new = sum(r.template not in template for r in (u, v))
                        c["both_new"] += int(new == 2)
                        c["any_new"] += int(new > 0)
                        c["strict_new"] += int(new == 2 and u.flags & 15 == 15)
                        c["raw_seen"] += int(u.text in known or v.text in known)
                        c["raw_both_new"] += int(u.text not in known and v.text not in known)
                        c["memorized"] += int(all(template.get(r.template) == {r.family} for r in (u, v)))
            if not c["pairs"]:
                continue
            totals.update(c)
            totals["images"] += 1
            for k in c:
                if c[k]:
                    totals["images_"+k] += 1
            totals["rule_sum"] += c["rule"]/c["pairs"]
            if split:
                totals["template_sum"] += c["memorized"]/c["pairs"]
        t = dict(totals)
        for name in ("images", "groups", "pairs", "images_both_new", "images_strict",
                     "images_opposed", "verify_groups", "choose_groups", "images_axis_order_strict"):
            t.setdefault(name, 0)
        for k in ["rule"] + (["template"] if split else []):
            s = t.pop(k+"_sum", 0)
            t[k+"_macro"] = round(s/t["images"], 9) if t["images"] else None
        result["hold" if split else "fit"] = t
    result["train_templates"] = len(template)
    result["ambiguous_templates"] = sum(len(v) != 1 for v in template.values())
    return result


def crossed(rows, boxes, train):
    """One shared object at a fixed mention slot, with another object changed."""
    anchors = defaultdict(set)
    flags = Counter()
    for r in rows:
        if r.mode not in ("choose", "verify") or r.family not in ("X", "Y"):
            continue
        x, y = (r.a, r.b) if r.forward else (r.b, r.a)
        for side, (a, b) in enumerate(((x, y), (y, x))):
            anchors[a, side, r.mode, r.family, r.template].add(b)
    switches = defaultdict(set)
    for (a, pos, mode, axis, template), values in anchors.items():
        j = int(axis == "Y")
        for x, y in combinations(sorted(values), 2):
            flags["shared_"+axis] = 1
            k = (a, pos, mode, x, y)
            switches[k].add(axis)
            obj = [boxes[2][v] for v in (a, x, y)]
            if not all(o[2] and o[3] for o in obj):
                continue
            dx, dy = (o[j]-obj[0][j] for o in obj[1:])
            if min(abs(dx), abs(dy))*1000 < 35*boxes[j]:
                continue
            switches[k].add(axis+"ok")
            flags["strict_"+axis] = 1
            if dx*dy < 0:
                flags["bracket_"+axis] = 1
            if template not in train:
                flags["new_strict_"+axis] = 1
    for kinds in switches.values():
        if {"X", "Y"} <= kinds:
            flags["four"] = 1
        if {"Xok", "Yok"} <= kinds:
            flags["strict_four"] = 1
    return flags


def extra(images, graphs):
    train = {r.template for im, rows in images.items() if not held(im)
             for r in rows if r.mode in ("verify", "choose")}
    result = {}
    for split in (False, True):
        counts = Counter()
        for im, rows in images.items():
            if held(im) != split:
                continue
            counts.update(crossed(rows, graphs[im], train))
            unions, attr = defaultdict(set), defaultdict(set)
            for r in rows:
                if r.mode in ("verify", "choose"):
                    unions[r.a, r.b].add(r.family)
                else:
                    attr[r.a, r.b, r.mode].add(r.family)
            counts["mixed_format_xy"] += int(any({"X", "Y"} <= x for x in unions.values()))
            counts["image_any_xy"] += int({"X", "Y"} <= {y for x in unions.values() for y in x})
            counts["attribute_multi"] += int(any(k[2] == "attribute" and len(x) > 1 for k, x in attr.items()))
            counts["compare_multi"] += int(any(k[2] == "compare" and len(x) > 1 for k, x in attr.items()))
        for k in ("strict_four", "four", "shared_X", "shared_Y", "strict_X", "strict_Y", "bracket_X",
                  "bracket_Y", "new_strict_X", "new_strict_Y"):
            counts.setdefault(k, 0)
        result["hold" if split else "fit"] = dict(counts)
    return result


def summarize(images, graphs):
    panels = {name: panel(images, keys) for name, keys in PANELS.items()}
    primary = panels["XY"]["hold"]
    gates = dict(images=primary["images"] >= 630, template=primary["images_both_new"] >= 630,
                 headroom=primary["rule_macro"] is not None and primary["rule_macro"] < .95)
    return dict(panels=panels, extra=extra(images, graphs), gates=gates,
                projected_only=all(gates.values()),
                needed={str(d): power(discord=d) for d in (.1, .2, .3, .5)})
