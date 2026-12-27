"""MQ74 evidence inventory and coupled-label audit over pinned training records.

python -B scripts/mq74_evidence.py MQ23 MQ57 MQ60 MQ61 HAKE HALPE VISOR_TRAIN NEW
Writes aggregate support, path diagnostics and a local-only provenance table.
"""
import argparse
from collections import Counter
from pathlib import Path
import numpy as np

from mq8_data import digest, dump
from mq16_fit import load, require
from mq22_contact import verify as visor
from mq23_join import interactions
from mq23_transfer import verify
from mq38_source import read, rebuild
from mq58_score import OLD, match
from mq60_score import SEAL
from mq61_score import array
from mq64_data import archive
from mq69_data import PHOTOS, TRAIN, VISOR
from mq73_external import index
from mq74_cells import cells

POSE = ("f8131ed997aa1c14c4f605ac1acab7dad01a079cf288800a318904af4f796a1a",
        "fc70647f4720c296bebaa1fd4681cad207f1af52a13a80806f4a51da996a1dba")


def walk(source, old, first, second):
    people, hoi, examples = source
    raw, flow = rebuild(source, old/"main", "main")
    files, prior, hashes, names = index(first, second)
    photos = {}
    for j, root in enumerate((first, second)):
        verify(root, {"blind/views.json": PHOTOS[j], "pose/joints.json": POSE[j]})
        for i, row in enumerate(load(root/"blind/views.json")):
            photos[row["sha"]] = (j, i, row)
    verify(second/"panel", {"seal.json": SEAL})
    verify(second/"panel", load(second/"panel/seal.json")["files"])
    truth = load(second/"panel/truth.json")
    found = set()
    links = ((name, t) for name, im in examples.items()
             for t in interactions(im["labels"], hoi, people.get(name, []), Counter()))
    result = []
    for r, (name, t) in zip(raw, links, strict=True):
        p = t["pose"]
        require(r["photo"] == name and r["person"] == p["person"] and
                all(r[k] == t[k] for k in ("side", "name", "obj")), "link")
        sha = files[name]
        w = p["points"]
        h = int(w[0][0] > w[1][0]) if r["wrist"] == "both" else None
        strict = bool(h is not None and r["people"] == 1 and t["iou"] >= .75
                      and abs(w[0][0]-w[1][0]) >= .035*r["size"][0])
        panel, pos = -1, -1
        if sha in photos:
            b, i, sel = photos[sha]
            if (sel["person"] == list(t["human"]) and sel["name"] == t["name"] and
                    (not b or p["person"] == truth[i]["person_id"])):
                if b:
                    require(w == truth[i]["points"] and t["side"] == truth[i]["side"], "truth")
                else:
                    require(h is not None and w[h] == sel["points"][0] and
                            w[1-h] == sel["points"][1] and list(t["obj"]) == sel["obj"], "selection")
                require(sha not in found, "multiple selected")
                panel, pos = b, i
                found.add(sha)
        result.append(dict(sha=sha, person=p["person"], noun=t["name"], y=t["side"],
                      count=r["people"], wrists=w, wrist=r["wrist"], iou=t["iou"], h=h,
                      strict=strict, panel=panel, pos=pos, new=name not in prior and sha not in photos,
                      shared=name in names or sha in hashes))
    require(len(result) == 4657 and found == set(photos), "source coverage")
    return result, flow


def describe(records):
    dual = [r for r in records if r["h"] is not None]
    def screen(rows):
        return cells([(r["sha"], r["person"], r["noun"], r["h"] ^ r["y"], r["h"]) for r in rows])
    return dict(rows=len(records), photos=len({r["sha"] for r in records}),
                nouns=len({r["noun"] for r in records}), wrist=Counter(r["wrist"] for r in records),
                multiple=sum(r["count"] > 1 for r in records), low_iou=sum(r["iou"] < .75 for r in records),
                covered=screen(dual), strict=screen([r for r in dual if r["strict"]]))


def counterfactual(a, h, y, left, reliable):
    """Sharp per-method intervals under up to k unknown flips of the reference order."""
    a, h, y, left, reliable = map(np.asarray, (a, h, y, left, reliable))
    require(a.shape == h.shape == y.shape == left.shape == reliable.shape and
            all(np.isin(v, [0, 1]).all() for v in (a, h, y, left)), "binary")
    action_bad, side_bad = a != (y ^ left), h != left
    both = action_bad & side_bad
    good = ~action_bad & ~side_bad
    right = (a ^ h) == y
    np.testing.assert_array_equal(right, good | both)
    def change(correct):
        return dict(correct=int(correct.sum()), gain=int(sum(correct & ~right)),
                    harm=int(sum(~correct & right)))
    def bounds(free, k):
        return [int(both.sum())-min(k, int(sum(free & both))),
                int(both.sum())+min(k, int(sum(free & good)))]
    z = {str(k): bounds(np.ones_like(right), k) for k in (1, 5, 10)}
    z["outside_strict"] = bounds(~reliable, len(a))
    return dict(n=len(a), both_right=int(sum(good)), both_wrong=int(sum(both)),
                only_action_wrong=int(sum(action_bad & ~side_bad)),
                only_identity_wrong=int(sum(side_bad & ~action_bad)), correct=int(sum(right)),
                strict_n=int(sum(reliable)), strict_both_wrong=int(sum(reliable & both)),
                fix_action=change(~side_bad), fix_identity=change(~action_bad), bounds=z)


def paths(first, records):
    verify(first/"score", {"seal.json": OLD})
    verify(first/"score", load(first/"score/seal.json")["files"])
    chosen = sorted([r for r in records if r["panel"] == 0], key=lambda r: r["pos"])
    z = {}
    for key in ("q4", "q8"):
        pred = load(first/"score"/(key+".json"))
        for i, (p, r) in enumerate(zip(pred, chosen, strict=True)):
            require(i == p["i"] == r["pos"] and r["noun"] == p["noun"] and
                    r["h"] == p["left"] and r["y"] == p["side"] and
                    p["target"] == p["side"] ^ p["left"], "selection order")
        def calc(field, paired):
            use = [i for i, r in enumerate(pred) if not paired or r["pose"] >= 0]
            return counterfactual(*[[pred[i][k] for i in use] for k in
                                    ("action", field, "side", "left")],
                                  [chosen[i]["strict"] for i in use])
        z[key] = dict(all=calc("identity", False), common=calc("identity", True),
                      pose=calc("pose", True))
    return z


def automatic(first, second, ref, records):
    archive(ref/"input", TRAIN)
    d = array(ref/"input/train.npz")
    chosen = {r["sha"]: r for r in records if r["panel"] >= 0}
    result = {}
    for j, folder in enumerate((first, second)):
        joints = load(folder/"pose/joints.json")
        items, clean = [], []
        c = Counter()
        for i in np.flatnonzero(d["block"] == j):
            r = chosen[d["sha"][i]]
            record = joints[r["pos"]]
            require(r["panel"] == j and r["pos"] == d["row"][i] and
                    record["sha"] == r["sha"] and r["noun"] == d["noun"][i] and
                    d["y"][i] == 2*r["y"]-1 and not record["evidence_verified"], "source")
            w = record["joints"][9:11]
            pts = sorted(p[:2] for p in w)
            swap, located = match(pts, r["wrists"])
            h = int(w[0][0] > w[1][0])
            require(swap >= 0 and d["ref"][i] == 1-2*swap and d["h"][i] == 1-2*h
                    and located == d["located"][i], "automatic position")
            unit = (r["sha"], r["person"], r["noun"], swap ^ r["y"], swap)
            items.append(unit)
            c["located"] += int(located)
            c["side_agrees"] += int(h == swap)
            c["both"] += int(located and h == swap)
            if r["strict"] and located:
                clean.append(unit)
        result[str(j)] = dict(counts=c, all=cells(items), strict_located=cells(clean))
    return result


def contact(folder):
    require(digest(folder/"seal.json") == VISOR, "VISOR")
    data, _ = visor(folder)
    dual = [r for r in data if len(r.get("targets", [])) == 2 and r["order"] is not None]
    pairs = [r for r in dual if r["targets"][0]["name"] != r["targets"][1]["name"]]
    reverse = [r for r in pairs if r["order"]]
    rows = [((r["video"], r["image"]), r["person"], t["name"], r["order"] ^ t["side"],
             r["order"]) for r in pairs for t in r["targets"]]
    people = [(person, person, name, a, h) for _, person, name, a, h in rows]
    return dict(frames=len(data), dual=len(dual), distinct=len(pairs), reversed=len(reverse),
                reverse_people=len({r["person"] for r in reverse}),
                reverse_videos=len({r["video"] for r in reverse}), by_frame=cells(rows),
                participant_distinct=cells(people)["four_distinct"])


def run(old, first, second, ref, hake, halpe, clip, dest):
    records, flow = walk(read(hake, halpe), old, first, second)
    cohorts = dict(all=records, first=[r for r in records if r["panel"] == 0],
                   second=[r for r in records if r["panel"] == 1],
                   others=[r for r in records if r["new"] and not r["shared"]])
    old_photos = {r["sha"] for r in records if r["panel"] >= 0}
    require(len(old_photos) == 354 and all(r["new"] == (r["sha"] not in old_photos)
                                             for r in records), "held out photos")
    names = [set(r["noun"] for r in cohorts[k]) for k in ("first", "second", "others")]
    require(not names[0] & names[1], "shared category")
    z = dict(flow=flow, shared=sum(r["shared"] for r in records),
             other_only=len(names[2]-names[0]-names[1]),
             cohorts={k: describe(v) for k, v in cohorts.items()},
             automatic=automatic(first, second, ref, records), paths=paths(first, records),
             visor=contact(clip))
    dest.mkdir()
    dump(dest/"rows.json", records)
    dump(dest/"summary.json", z)
    print("Cohorts", {k: len(v) for k, v in cohorts.items()})
    print("Shared labels", z["paths"])
    print("Contact", z["visor"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("old", "first", "second", "ref", "hake", "halpe", "clip", "dest"):
        cli.add_argument(k, type=Path)
    run(**vars(cli.parse_args()))
