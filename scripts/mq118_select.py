"""Freeze MQ118 review choices using only historical prompts and automatic wrists.

python -B scripts/mq118_select.py MQ57 MQ58 MQ59 MQ60 MQ87 MQ90 NEW
Writes private geometry and job indices. Only coverage.json is public.
"""
import argparse
from pathlib import Path

from mq8_data import digest, dump
from mq58_pose import inside, pair
from mq59_data import GEO, build
from mq77_inputs import load, seal
from mq77_policy import require
from mq90_detect import requests
from mq90_inputs import SIZES, CPOSE, route
from mq106_inputs import POSE

PLAN = Path(__file__).resolve().parents[1]/"reports/mq118_wrist/protocol.md"
PANELS = tuple(SIZES)
SINGLE = dict(zip(PANELS, (26, 65, 11)))
QUOTA = dict(zip(PANELS, (8, 19, 3)))
TRANSFER = "136c0107b2c663c705c50f2cae5f23658b99088b1faa543c79eb2427c36b47a7"
WEAK = "6f1a14daca99becb019cb573dc668a6cce00ede3e5e22225f866f8b63f4be029"


def rank(rows, k):
    """Rank the single reliable wrist itself. Never use a confidence gap."""
    pool = [r for r in rows if abs(r["state"]) == 1]
    require(0 <= k <= len(pool) and all(r["confidence"] >= .5 for r in pool), "rank")
    return {r["sha"] for r in sorted(pool, key=lambda x: (x["confidence"], x["sha"]))[:k]}


def position(v, wrists, jobs, ref):
    if ref is None:
        return
    j, flip = ref
    item = jobs[j]
    require(all(item[k] == v[k] for k in ("name", "i", "person", "size", "sha")), "job identity")
    proposal = pair(wrists)
    require(all(inside(w, v["size"]) for w in wrists) and proposal and
            flip == proposal["left"] and proposal["points"] == item["points"], "automatic coordinates")


def archive(first, original, weak, transfer, crossed, root):
    seal(original/"geometry", GEO)
    seal(weak/"inputs", WEAK)
    seal(transfer/"pose", TRANSFER)
    seal(crossed/"pose", CPOSE)
    weak_jobs, weak_map = build(first, original)
    require(weak_jobs == load(weak/"inputs/jobs.json") and weak_map == load(weak/"inputs/map.json"),
            "weak geometry")
    req = requests(root/"requests.json")
    records, coverage = [], {}
    for name, src, pin in zip(PANELS, (first, transfer, crossed), POSE, strict=True):
        source = name == "source"
        folder = original/"geometry" if source else src/"pose"
        jobs, mapping = (load(folder/f"{k}.json") for k in ("jobs", "map"))
        joints = load(src/"pose/joints.json", pin)
        views = (load(folder/"inputs.json") if source else [jobs[m["direct"]] for m in mapping])
        rows = []
        for i, (v, joint, m) in enumerate(zip(views, joints, mapping, strict=True)):
            stub = req[len(records)+i]
            require(v["sha"] == joint["sha"] == stub["sha"] and v["name"] == stub["name"]
                    and v["size"] == stub["size"] and Path(v["image"]).name == stub["file"]
                    and joint["i"] == i and joint["evidence_verified"] is False, "request binding")
            if not source:
                require(v["i"] == i and not v["points"], "direct prompt")
            else:
                require(m["i"] == i, "source order")
            wrists = joint["joints"][9:11]
            state, h = route(wrists, v["size"])
            one = abs(state) == 1
            info = dict(panel=name, i=i, **{k: v[k] for k in ("name", "sha", "person", "size")})
            if source:
                require(bool(weak_map[i]) == one, "source availability")
                if one:
                    require(weak_map[i]["anchor"] == int(state > 0), "reliable wrist")
            action = m["refs"]["R"] if source else m["action"]
            normal = action if state == 3 else None
            require(bool(normal) == (state == 3), "pair availability")
            position(info, wrists, jobs, normal)
            ref = None
            if one and name != "crossed":
                ref = weak_map[i]["refs"]["W"] if source else action
                expected = all(inside(w, v["size"]) for w in wrists) and pair(wrists) is not None
                require(bool(ref) == expected, "missing weak observation")
                position(info, wrists, weak_jobs if source else jobs, ref)
            confidence = wrists[int(state > 0)][2] if one else None
            rows.append(dict(info, state=state, h=h, confidence=confidence, direct=i if source else m["direct"],
                             primary=normal, weak=ref))
        pool = [r for r in rows if r["confidence"] is not None]
        require((len(rows), len({r["name"] for r in rows})) == SIZES[name]
                and len(pool) == SINGLE[name] and round(len(pool)*13/44) == QUOTA[name], "cohort")
        picked = rank(rows, QUOTA[name])
        for r in rows:
            r["selected"] = r["sha"] in picked
        chosen = [r for r in rows if r["selected"]]
        coverage[name] = dict(n=len(rows), nouns=SIZES[name][1], pairs=sum(r["state"] == 3 for r in rows),
                              single=len(pool), single_nouns=len({r["name"] for r in pool}),
                              selected=len(chosen), selected_nouns=len({r["name"] for r in chosen}),
                              unique_confidence=len({r["confidence"] for r in pool}),
                              weak=None if name == "crossed" else sum(bool(r["weak"]) for r in pool),
                              selected_weak=None if name == "crossed" else sum(bool(r["weak"]) for r in chosen))
        records.extend(rows)
    names = [{r["name"] for r in records if r["panel"] == key} for key in PANELS]
    require(len({r["sha"] for r in records}) == len(req) == 422
            and names[0].isdisjoint(names[1]) and names[2] <= names[0] | names[1], "panel overlap")
    return records, coverage


def main(first, original, weak, transfer, crossed, root, out):
    records, coverage = archive(first, original, weak, transfer, crossed, root)
    out.mkdir()
    dump(out/"rows.json", records)
    dump(out/"coverage.json", coverage)
    dump(out/"seal.json", dict(code=digest(Path(__file__)), plan=digest(PLAN), pose=POSE,
                               files={p.name: digest(p) for p in out.iterdir()}))
    print(coverage, digest(out/"seal.json"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("paths", nargs=7, type=Path)
    main(*cli.parse_args().paths)
