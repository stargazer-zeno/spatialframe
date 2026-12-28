"""Freeze the MQ134 training cohort and remeasure the selected person, without answers.

python -B scripts/mq134_select.py MQ16 MQ31 MQ32 MQ33 MQ66 MQ121 MQ122 MQ124 MQ132 NEW
The private array includes routing and pose diagnostics. Publish only coverage.json.
"""
import argparse
from collections import Counter
import math
from pathlib import Path

import numpy as np

from mq8_data import digest, dump, read
from mq30_data import components, plan
import mq33_inputs as capture
from mq33_routing import choose, regions
from mq39_track import link
from mq61_score import array
from mq66_predict import inspect
from mq72_agent import RULES
from mq72_observe import measurements
from mq77_inputs import load, seal
from mq77_policy import require
from mq105_prepare import SOURCES
from mq123_inputs import SELECTED
import mq124_policy as policy

PLAN = Path(__file__).resolve().parents[1]/"reports/mq134_crop/protocol.md"
REC = "f5fd625320d9f02792175fb0c6bae079162803b22d72c45a462afa24b1f8b1be"
CHOICES = "59fc27786ef55efbbab19ede60d19779b673dd3979c77df9e12120cc2e8d61b8"
MEASURES = "33be5943bd38d0c0d185efc55fdcff436440ace7d94e1367a54404cd7262a9dc"
ROSTER = "094a2c0e475d7b33cefc7579f617451dc12127df64336a6df70e8e22cf16c6b5"
same = np.testing.assert_array_equal


def target_link(frame, crop, size, part):
    """Compare individual named landmarks. Missing comparison never certifies a side."""
    require(part in ("foot", "leg"), "limb")
    pairs = [(13, 14), (15, 16)] if part == "leg" else [(17, 20), (18, 21), (19, 22)]
    def reliable(p):
        return p[2] >= .5 and 0 <= p[0] < size[0] and 0 <= p[1] < size[1]
    counts = Counter()
    for l, r in pairs:
        for a, b in ((l, r), (r, l)):
            if not reliable(frame[a]):
                continue
            if not (reliable(crop[a]) and reliable(crop[b])):
                counts["missing"] += 1
                continue
            d, alt = (math.dist(frame[a][:2], crop[k][:2]) for k in (a, b))
            counts["same" if d < alt else "opposite" if d > alt else "tie"] += 1
            if d > .05*math.hypot(*size):
                counts["moved"] += 1
    if counts["opposite"]:
        verdict = "conflict"
    elif counts["moved"]:
        verdict = "moved"
    elif counts["missing"] or counts["tie"] or not counts["same"]:
        verdict = "unknown"
    else:
        verdict = "same"
    return verdict, [counts[key] for key in ("same", "opposite", "tie", "missing", "moved")]


def observe(question, part, request, raw, size):
    boxes, info = regions(request, raw["det"], size)
    require([list(b) for b in boxes] == raw["boxes"] and
            np.shape(raw["joints"]) == (len(boxes), 133, 3) and np.isfinite(raw["joints"]).all(),
            "box or pose mismatch")
    j, why = choose("question", question, request, boxes, info)
    frame = raw["joints"][0]
    code, _, _, base, prior = policy.observe(question, frame, size)
    require(not prior[0] and not measurements(frame, size, part)[0], "already covered")
    row = dict(code=code, base=base, allowed=code in RULES, index=-1, reason=why,
               outcome="no_person_selected", vote=0, alt=0, target="none", torso="none",
               landmarks=[0]*5, categories=1+int(bool(request["noun"])))
    if j is not None:
        require(j > 0, "frame supplied as person")
        # The RTMW backend already transformed these coordinates back to frame pixels.
        crop = raw["joints"][j]
        _, _, _, state, votes = policy.observe(question, crop, size)
        h, _ = measurements(crop, size, part)
        status, counts = target_link(frame, crop, size, part)
        row.update(index=j, outcome=state, vote=int(votes[0]), alt=int(h), target=status,
                   landmarks=counts, torso=link(frame, crop, size)["status"])
    return row


def library(source, chains, requests, lower, rec, original, base, measures, prior):
    public, idx, _, parts = plan(source)
    for path, pin in ((prior/"selected", ROSTER), (measures/"selected", MEASURES),
                      (base/"selected", SELECTED), (original/"selected", CHOICES),
                      (rec/"predictions", REC), (lower/"data", SOURCES["lower"])):
        seal(path, pin)
    meta = load(lower/"data/metadata.json")
    require(meta["mode"] == "full" and meta["model_forward"] and meta["code"] == capture.sources()
            and meta["weights"] == capture.WEIGHTS and meta["revision"] == capture.REVISION
            and meta["upstream"] == list(capture.UPSTREAM), "MQ33 capture")
    d = array(prior/"selected/roster.npz")
    ids, lower_rows = d["ids"], d["part"] != "hand"
    same(d["group"], components(public, idx)[ids])
    same(d["part"], parts[ids])
    same(d["sha"], [public[i]["sha"] for i in ids])
    old = array(rec/"predictions/masks.npz")
    for k in ("ids", "part", "group", "sha"):
        same(d[k][lower_rows], old[k])
    for p in (original/"selected/routes.npz", measures/"selected/measures.npz"):
        data = array(p)
        at = np.argsort(data["ids"])
        for k in ("ids", "part", "group", "sha"):
            same(d[k], data[k][at])
        same(data["h"][at][lower_rows], old["h"])
        if "recover" in data:
            d["recover"] = data["recover"][at]
            same(d["recover"][lower_rows], (old["h"] == 0) & (old["g"] != 0))
        else:
            d["eligible"] = lower_rows & (data["h"][at] == 0) & (data["M"][at] == 0)
            same(data["M"][at] != 0, d["route"] == "geometry")
    same(d["eligible"], lower_rows & np.isin(d["route"], ["single", "restored", "direct"]))
    same([sum(d["eligible"] & (d["route"] == m)) for m in ("single", "restored", "direct")], [42,23,51])
    raw, display = [read(lower/"data"/(k+".jsonl")) for k in ("raw", "diagnostics")]
    items = capture.rows(chains, requests, "full")
    previous = {r["i"]: r for r in load(base/"selected/rows.json")}
    rows = {}
    for (j, image, act, req), record, diag in zip(items, raw, display, strict=True):
        i = image["index"]
        require(i == old["ids"][j] and record["i"] == j and record["sha"] == image["sha"] == public[i]["sha"]
                and act["question"] == public[i]["question"] and act["part"] == parts[i]
                and record["boxes"][0] == [0, 0, *image["size"]] and not diag["subject_verified"],
                "source binding")
        ix = int(np.searchsorted(ids, i))
        if not d["eligible"][ix]:
            continue
        r = observe(act["question"], act["part"], req, record, image["size"])
        chosen = diag["selection"]["question"]
        require(r["index"] == (chosen["index"] if chosen["index"] is not None else -1)
                and r["reason"] == chosen["reason"] and r["alt"] == old["g"][j], "question location")
        if r["index"] > 0:
            inspect(record["joints"][r["index"]], image["size"], parts[i], r["alt"])
        row = previous[i]
        require(row["kind"] == d["route"][ix] and row["sha"] == image["sha"]
                and row["vote"] == old["side"][j], "legacy fallback")
        if row["kind"] != "single":
            require(row["use"]["detector"] == r["categories"] and row["use"]["crop"] == int(r["index"] > 0),
                    "legacy cost")
        rows[ix] = r
    same(sorted(rows), np.flatnonzero(d["eligible"]))
    for key, value in next(iter(rows.values())).items():
        empty = "" if isinstance(value, str) else [0]*5 if isinstance(value, list) else 0
        d[key] = np.asarray([rows[j][key] if j in rows else empty for j in range(len(ids))])
    d["allowed"] = d["allowed"].astype(bool)
    d["active"] = d["vote"] != 0
    d["safe"] = d["active"] & (d["target"] == "same") & (d["torso"] == "clear")
    same(d["active"], d["outcome"] == "accepted")
    return d


def coverage(d, mask):
    def histogram(k):
        return dict(Counter(d[k][mask]))
    return dict(n=int(mask.sum()), groups=len(set(d["group"][mask])), part=histogram("part"),
                routes=histogram("route"), selected=int((d["index"][mask] > 0).sum()),
                categories=int(d["categories"][mask].sum()), alternative=int((d["alt"][mask] != 0).sum()),
                reasons=histogram("reason"), rules=histogram("code"), full=histogram("base"),
                outcomes=histogram("outcome"), target=histogram("target"), torso=histogram("torso"),
                same_opposite_tie_missing_moved=d["landmarks"][mask].sum(0).tolist())


def main(*paths):
    d = library(*paths[:-1])
    out = paths[-1]
    scopes = dict(eligible=d["eligible"], active=d["active"], safe=d["safe"])
    for k in ("eligible", "active"):
        for p in ("foot", "leg", "single", "restored", "direct"):
            scopes[k+"_"+p] = d[k] & ((d["part"] == p) | (d["route"] == p))
    summary = {k: coverage(d, m) for k, m in scopes.items()}
    out.mkdir()
    np.savez(out/"roster.npz", **d)
    dump(out/"coverage.json", summary)
    dump(out/"seal.json", dict(code=digest(Path(__file__)), plan=digest(PLAN), policy=digest(Path(policy.__file__)),
                               files={k: digest(out/k) for k in ("roster.npz", "coverage.json")}))
    print(summary["eligible"]["outcomes"], summary["active"], digest(out/"seal.json"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("paths", nargs=10, type=Path)
    main(*cli.parse_args().paths)
