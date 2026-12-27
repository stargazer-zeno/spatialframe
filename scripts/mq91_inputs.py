"""Prepare the MQ91 MirrorQA training panel with MQ53's fixed 4B donor table.

python -B scripts/mq91_inputs.py BASE GRID INPUT MQ54 MQ55 MQ67 NEW
BASE is MQ16, GRID is MQ51/capture and INPUT is MQ53/input. The remaining
sources are run roots. Only row identifiers, pose and design fields are read
from the old NumPy archives. No answer file or model response is decoded.
Keep rows.json private. coverage.json contains only aggregate design checks.
"""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from mq8_data import digest, dump
from mq16_fit import load, require
from mq30_data import plan
from mq51_audit import GRID
from mq52_inputs import norm
from mq53_fit import align
from mq53_vision import INPUT
from mq55_capture import MAP

HISTORY = {
    "mq54": "0daeaa91c4b361a0ac1c0e99210c81cf96faf1a68c0d7aec793cb4a0502664e0",
    "mq55": "01eb17719937fb95acabba7d57a87c84ea4f9fb2894f841fd61e65822aa825d2",
    "mq67": "ff1c88805a21bff5bd0a0fccc5f5dcdc3fc7e45b01fc47139e2174632ed22414",
}
PARTS = ("hand", "foot", "leg")


def pinned(folder, pin, name):
    manifest = folder/"seal.json"
    require(digest(manifest) == pin, "source seal")
    path = folder/name
    require(digest(path) == load(manifest)["files"][name], "source component")
    return path


def archive_fields(folder, stage, key):
    """Whitelist array members before decompressing any per-row metadata."""
    fields = {"mq54": ("ids", "h"), "mq55": ("ids", "h", "dy"),
              "mq67": ("ids", "use", "part", "linked")}[stage]
    path = pinned(folder, HISTORY[stage], key+".npz")
    with np.load(path, allow_pickle=False) as arrays:
        return {field: arrays[field] for field in fields}


def history(key, table, meta, dy, mq54, mq55, mq67):
    records, ids, pair, _, linked, _ = table
    early = archive_fields(mq54/"score", "mq54", key)
    later = archive_fields(mq55/"score", "mq55", key)
    audit = archive_fields(mq67/"predictions", "mq67", key)
    for d in (early, later, audit):
        np.testing.assert_array_equal(ids, d["ids"])
    np.testing.assert_array_equal(dy, later["dy"])
    require(not np.any((dy != 0) & ~pair), "shift without points")
    h = np.where(pair, early["h"], 0)
    np.testing.assert_array_equal(h, np.where(pair, later["h"], 0))
    require(h.shape == pair.shape and np.isin(h[pair], (-1, 1)).all(), "pose mapping")
    use = (dy != 0) & np.array([r["donor"] is not None for r in records])
    np.testing.assert_array_equal(use, audit["use"])
    np.testing.assert_array_equal(meta[3][ids[use]], audit["part"])
    np.testing.assert_array_equal(linked[use], audit["linked"])
    return h.astype(int), use


def assemble(meta, geometry, shifts, q4, q8, h, main):
    public, idx, folds, parts = meta
    records, ids, pair, group, linked, _ = q4
    positions = {int(i): j for j, i in enumerate(ids)}
    out = []
    for n, (r, other, g, move) in enumerate(zip(records, q8[0], geometry, shifts, strict=True)):
        i, j = r["i"], r["donor"]
        question = public[i]
        photo = {k: r["photo"][k] for k in ("name", "sha", "size")}
        require(i == ids[n] == other["i"] == g["i"] == move["i"] and
                photo["name"] == question["name"] and photo["sha"] == question["sha"] == g["sha"]
                and photo["size"] == g["size"] and question["question"] == r["question"]
                and r["part"] == g["part"] == move["part"] == parts[i]
                and r["pilot"] == g["pilot"] == move["pilot"] and r["fold"] == folds[i]
                and all(r[k] == other[k] for k in ("photo", "question", "part", "pilot", "fold")),
                "panel alignment")
        xy, dy = g["xy"] or [], move["dy"]
        require(type(dy) is int and bool(dy) == (move["reason"] == "shift")
                and bool(xy) == bool(pair[n]) == bool(h[n]), "placement")
        if xy:
            pts = np.asarray(xy)
            require(pts.shape == (2, 2) and pts[0, 0] < pts[1, 0] and all(
                np.all((p >= 0) & (p < photo["size"])) for p in (pts, pts+[0, dy])), "points")
        wrong = None
        if j is not None:
            wrong = public[j]["question"]
            require(j in positions and parts[i] == parts[j] and folds[i] == folds[j]
                    and idx[i]["group"] != idx[j]["group"] and photo["sha"] != public[j]["sha"]
                    and norm(wrong) != norm(r["question"]), "question mismatch")
            if xy:
                require(group[n] != group[positions[j]] and linked[n] == linked[positions[j]],
                        "donor components")
        require((j is None) == (r["match"] == "missing"), "missing donor")
        out.append(dict(i=i, photo=photo, part=r["part"], question=r["question"],
                        options=question["options"], wrong=wrong, xy=xy, dy=dy, h=int(h[n]),
                        donor=j, group=int(group[n]), linked=int(linked[n]),
                        common=bool(main[n] and other["donor"] == j), pilot=bool(r["pilot"]),
                        fold=int(folds[i])))
    return out


def coverage(rows):
    def counts(subset):
        return dict(n=len(subset), parts=dict(Counter(r["part"] for r in subset)),
                    group=len({r["group"] for r in subset}), linked=len({r["linked"] for r in subset}),
                    donors=len({r["donor"] for r in subset if r["donor"] is not None}),
                    pilot=sum(r["pilot"] for r in subset))

    pairs = [r for r in rows if r["xy"]]
    moved = [r for r in pairs if r["dy"]]
    main = [r for r in moved if r["donor"] is not None]
    common = [r for r in main if r["common"]]
    result = {k: counts(seq) for k, seq in (("all", rows), ("pair", pairs), ("move", moved),
                                            ("main", main), ("common", common))}
    for k, expected in (("all", (240, 245, 124, 484, 176, 40)),
                        ("pair", (184, 168, 83, 363, 95, 14)),
                        ("move", (167, 154, 83, 339, 94, 12))):
        v = result[k]
        require(tuple(v["parts"][p] for p in PARTS) + (v["group"], v["linked"], v["pilot"])
                == expected, "historical coverage "+k)
    v = result["main"]
    require(v["parts"] == dict(hand=163, foot=154, leg=82) and v["group"] == 334
            and v["linked"] == 90 and v["donors"] == 164 and len(common) == 394, "main support")
    result["main_by_part"] = {p: counts([r for r in main if r["part"] == p]) for p in PARTS}
    result["excluded"] = dict(no_pair=len(rows)-len(pairs), no_move=len(pairs)-len(moved),
                              no_donor=len(moved)-len(main))
    return result


def run(base, grid, inputs, mq54, mq55, mq67, out):
    meta = plan(base)
    geometry = load(pinned(grid, GRID, "grid.json"))
    shifts = load(pinned(mq55/"map", MAP, "rows.json"))
    dy = np.array([m["dy"] for m in shifts])
    q4, q8 = (align(inputs, key, meta) for key in ("q4", "q8"))
    for field in (1, 2, 3):
        np.testing.assert_array_equal(q4[field], q8[field])
    h, main = history("q4", q4, meta, dy, mq54, mq55, mq67)
    h8, use8 = history("q8", q8, meta, dy, mq54, mq55, mq67)
    np.testing.assert_array_equal(h, h8)
    np.testing.assert_array_equal(main, use8)
    rows = assemble(meta, geometry, shifts, q4, q8, h, main)
    report = coverage(rows)
    refs = dict(mq16=digest(base/"plan/seal.json"), grid=GRID, inputs=INPUT, layout=MAP, **HISTORY)
    out.mkdir()
    dump(out/"rows.json", rows)
    dump(out/"coverage.json", report)
    dump(out/"seal.json", dict(code=digest(Path(__file__)), sources=refs, donors="q4",
                               files={k: digest(out/k) for k in ("rows.json", "coverage.json")}))
    print("MQ91", report, digest(out/"seal.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs=7, type=Path)
    run(*parser.parse_args().paths)
