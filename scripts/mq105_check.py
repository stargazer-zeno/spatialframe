"""MQ105 post-score count audit and exact same-quota random reference.

python -B scripts/mq105_check.py MQ16 MQ88 MQ89 INPUTS RAW CONTACT RESULTS_JSON NEW_JSON
Recount only the frozen allocations. No policy or threshold selection.
"""
import argparse
from collections import Counter
from math import comb, log, exp
from pathlib import Path

from mq8_data import digest, dump
from mq77_inputs import seal, load
from mq77_policy import require
from mq89_extract import archive, recover
from mq101_audit import answers

RESULT = "e5cc9dab5df85a69f85ee772a145a15b441381a4cd169b113795c535e2b7e0fd"
CONTACT = "975cbf877229cd0dad38aca88e4df349168f36161c1dc687d83bccb511dc8f26"


def random_net(gains, harms, ties, k):
    """Number of subsets giving each net change when sampling without replacement."""
    out = Counter()
    require(min(gains, harms, ties, k) >= 0 and k <= gains+harms+ties, "invalid allocation")
    for up in range(min(gains, k)+1):
        for down in range(min(harms, k-up)+1):
            rest = k-up-down
            if rest <= ties:
                out[up-down] += comb(gains, up)*comb(harms, down)*comb(ties, rest)
    require(sum(out.values()) == comb(gains+harms+ties, k), "missing allocations")
    return out


def recount(rows, raw, targets, report):
    pred = {r["i"]: r for r in raw}
    hits, options, benefit, selected = Counter(), Counter(), {}, Counter()
    base = report["policies"]["identity"]["correct"]
    for r, y in zip(rows, targets, strict=True):
        e = r["E"]
        restore = full = zoom = e
        if r["i"] in pred:
            a = pred[r["i"]]
            for idx, key in enumerate(a["arms"]):
                values = a["logits"][2*idx:2*idx+2]
                delta = [log((exp(z[8])+exp(z[9]))/(exp(z[6])+exp(z[7]))) for z in values]
                margin = (delta[0]-delta[1])/2
                answer = (0 if abs(margin) <= 1e-12 else (1 if margin > 0 else -1)) * (r["h"] or r["alt_h"])
                if key == "restore":
                    restore = answer
                elif key == "full":
                    full = answer
                elif key == "zoom":
                    zoom = answer
                else:
                    raise ValueError(key)
        z = -restore if r["identity"] else restore
        answers_by_name = dict(E=e, restore=restore, identity=z)
        for name in ("random", "margin", "agent"):
            answers_by_name[name] = zoom if r[name] and zoom else z
        answers_by_name["control"] = full if r["agent"] and full else z
        eligible = bool(r["h"]) and not r["identity"]
        answers_by_name["all"] = zoom if eligible and zoom else z
        hits.update(k for k, v in answers_by_name.items() if v == y)
        if eligible:
            k = r["part"]
            gain = int(answers_by_name["all"] == y) - int(z == y)
            benefit.setdefault(k, Counter())[gain] += 1
            if r["agent"]:
                selected[k] += 1
        if r["h"]:
            options["full"] += int(full == y)
            options["zoom"] += int(zoom == y)
    require(hits == {k: v["correct"] for k, v in report["policies"].items()}, "policy recount")
    change = report["action"]["all"]["F_to_Z"]
    require([options["full"], options["zoom"]] == [change["before"], change["after"]], "action")
    net, strata = Counter({0: 1}), {}
    for k, c in benefit.items():
        strata[k] = dict(gain=c[1], harm=c[-1], keep=c[0], draws=selected[k])
        cur = random_net(c[1], c[-1], c[0], selected[k])
        joint = Counter()
        for a, count in cur.items():
            for b, other in net.items():
                joint[a+b] += count * other
        net = joint
    total = sum(net.values())

    def quantile(percent):
        count = 0
        for v in sorted(net):
            count += net[v]
            if count*1000 >= percent*total:
                return base + v

    return dict(arms=dict(hits), by_part=strata,
                exact_random=dict(mean=base+sum(v*n for v, n in net.items())/total,
                                  central95=[quantile(25), quantile(975)],
                                  at_least_agent=sum(n for v, n in net.items() if base+v >= hits["agent"])/total))


def contacts(previous, data, folder):
    result = load(folder/"contact.json", CONTACT)
    require(digest(folder/"pairs.json") == result["pairs"]
            and digest(folder/"decisions.json") == result["decisions"], "contact locks")
    rows, stages, _ = archive(previous)
    obs = recover(data/"data")
    ids = stages["clean"]
    pairs = load(folder/"pairs.json")
    clips = set()
    for (i, j), (k, t) in pairs:
        a, b = rows[i], rows[k]
        require(a["gold"][j] == -1 and b["gold"][t] == 1 and
                a["targets"][j]["name"] == b["targets"][t]["name"] and
                all(a[key] == b[key] for key in ("video", "person", "order")) and
                all(a[key][j] == b[key][t] for key in ("classes", "horizontal", "near")), "stratum")
        clips.update((r["video"], r["clip"]) for r in (a, b))
    require(len(clips) == 2*len(pairs), "clip reuse")
    counts = {}
    for name, index in (("B", 0), ("V", 4), ("H", 5)):
        wins = set()
        for i in ids:
            for j in range(2):
                v = obs[i][j]
                area, x, y = v["values"][index]
                a, b = v["den"]
                delta = y*a-x*b
                pick = v["fallback"] if not area or abs(delta) <= 1e-10*a*b else (1 if delta > 0 else -1)
                if pick == rows[i]["gold"][j]:
                    wins.add((i, j))
        values = dict(queries=len(wins), frames=sum((i, 0) in wins and (i, 1) in wins for i in ids),
                      opposite=sum(tuple(a) in wins and tuple(b) in wins for a, b in pairs))
        require(all(result[k]["hits"][name] == v for k, v in values.items()), "contact recount")
        counts[name] = values
    return counts


def main(source, previous, data, inputs, raw, contact, report, out):
    info = load(report, RESULT)
    seal(inputs, info["input_sha"])
    seal(raw, info["raw_sha"])
    rows = load(inputs/"rows.json")
    y, _ = answers(source, [r["i"] for r in rows])
    audit = recount(rows, load(raw/"logits.json"), y, info)
    audit["contact"] = contacts(previous, data, contact)
    audit.update(report=RESULT, source=CONTACT)
    dump(out, audit)
    print(audit)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("paths", nargs=8, type=Path)
    main(*cli.parse_args().paths)
