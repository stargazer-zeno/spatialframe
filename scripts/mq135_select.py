"""Freeze MQ135 person choices and anatomical rules without training answers.

python -B scripts/mq135_select.py MQ16 MQ33 MQ134 NEW
Writes private per-image observations plus anonymous coverage counts.
"""
import argparse
from pathlib import Path

import numpy as np

from mq8_data import digest, dump, read
from mq30_data import plan
from mq32_subject import route
from mq33_routing import regions, choose
from mq72_agent import execute, RULES
from mq77_inputs import seal
from mq77_policy import require
from mq105_prepare import SOURCES
import mq124_policy as policy
from mq134_lock import selection

PLAN = Path(__file__).resolve().parents[1]/"reports/mq135_controls/protocol.md"
PRIOR = "373e2a5870eaa8395d15b4eea21bac72c7a56270e62711d5b52aa0af451d3b9c"
ARMS = ("QG", "AG", "QH", "AH", "QF", "AF")
same = np.testing.assert_array_equal


def choices(q, raw, size):
    """Share every rejection. A raw largest-box proposal alone never authorizes a pose."""
    cue, noun = route(q)
    req = dict(cue=cue, noun=noun)
    boxes, info = regions(req, raw["det"], size)
    require(raw["boxes"] == [list(b) for b in boxes] and
            np.shape(raw["joints"]) == (len(boxes), 133, 3), "misaligned crop array")
    question, _ = choose("question", q, req, boxes, info)
    largest, _ = choose("largest", q, req, boxes, info)
    return question, largest, info["people"]


def observe(q, pts, size):
    code, obs, _, _, votes = policy.observe(q, pts, size)
    higher = execute("up", obs)
    require(votes[1] == (higher if votes[0] else 0), "height policy")
    return np.array([votes[0], votes[1], higher], int)


def scopes(d, z):
    eligible = d["eligible"]
    scan = eligible & (d["allowed"] | (d["route"] != "single"))
    q = d["index"] > 0
    area = z["area"] > 0
    multi = z["people"] > 1
    switch = q & area & (z["area"] != d["index"])
    g, a = z["QG"] != 0, z["AG"] != 0
    both = g & a
    return dict(eligible=eligible, scan=scan, selected=scan & q, many_selected=scan & q & multi,
                different=scan & switch, different_all=switch, different_rule=switch & d["allowed"],
                q_support=g, a_support=a, both=both, q_only=g & ~a, a_only=a & ~g,
                q_higher=(z["QF"] != 0) & ~g, a_higher=(z["AF"] != 0) & ~a,
                q_disagree=g & (z["QH"] != 0) & (z["QG"] != z["QH"]),
                a_disagree=a & (z["AH"] != 0) & (z["AG"] != z["AH"]),
                same_person_rule_disagree=both & ~switch & (z["QG"] != z["QH"]))


def count(d, z, ix):
    q, area = d["index"] > 0, z["area"] > 0
    def n(m):
        return int((ix & m).sum())
    return dict(n=int(ix.sum()), groups=len(set(d["group"][ix])),
                foot=n(d["part"] == "foot"), leg=n(d["part"] == "leg"),
                multiple=n(z["people"] > 1), selected=n(q), selected_multiple=n(q & (z["people"] > 1)),
                raw_area=n(area), area_without_permission=n(area & ~q), tied_after_q=n(q & ~area),
                different=n(q & area & (z["area"] != d["index"])),
                supported={k: n(z[k] != 0) for k in ARMS})


def main(source, lower, previous, out):
    d = selection(previous, PRIOR)
    public, _, _, parts = plan(source)
    seal(lower/"data", SOURCES["lower"])
    raw, diag = [read(lower/"data"/(k+".jsonl")) for k in ("raw", "diagnostics")]
    data = {r["sha"]: (r, t["selection"]) for r, t in zip(raw, diag, strict=True)}
    require(len(data) == 369, "inventory")
    n = len(d["ids"])
    z = dict(ids=d["ids"], area=np.full(n, -1), people=np.zeros(n, int),
             **{k: np.zeros(n, int) for k in ARMS})
    for i in np.flatnonzero(d["eligible"]):
        idx = d["ids"][i]
        item = public[idx]
        require(item["sha"] == d["sha"][i] and parts[idx] == d["part"][i], "source binding")
        row, ref = data[item["sha"]]
        size, q = row["boxes"][0][2:], item["question"]
        j, k, num = choices(q, row, size)
        require(ref["question"]["index"] == j and ref["largest"]["index"] == k and
                d["index"][i] == (j or -1), "selection drift")
        z["people"][i], z["area"][i] = num, k or -1
        require(d["allowed"][i] == (d["code"][i] in RULES), "strict gate")
        if j is None:
            continue
        for prefix, person in (("Q", j), ("A", k)):
            if person is not None:
                require(person > 0, "invalid person")
                values = observe(q, row["joints"][person], size)
                for suffix, value in zip("GHF", values, strict=True):
                    z[prefix+suffix][i] = value
    same(z["QG"], d["vote"])
    panels = scopes(d, z)
    summary = {k: count(d, z, ix) for k, ix in panels.items()}
    require(summary["eligible"]["n"] == 116 and summary["scan"]["n"] == 96 and
            summary["selected"]["n"] == 54 and summary["q_support"]["n"] == 11, "original coverage")
    out.mkdir()
    np.savez(out/"observations.npz", **z)
    dump(out/"coverage.json", summary)
    dump(out/"seal.json", dict(code=digest(Path(__file__)), prior=PRIOR, plan=digest(PLAN),
         policy=digest(Path(policy.__file__)), capture=SOURCES["lower"],
         files={k: digest(out/k) for k in ("observations.npz", "coverage.json")}))
    print(summary["eligible"], summary["scan"])
    print(summary["different_rule"], digest(out/"seal.json"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("paths", nargs=4, type=Path)
    main(*cli.parse_args().paths)
