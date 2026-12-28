"""Freeze the 16 MQ133 predictions and row-aligned cost ledger before scoring.

python -B scripts/mq133_lock.py MQ122 MQ132 NEW
Only costs.json goes into the report. Neither inputs nor routes use paired labels.
"""
import argparse
from pathlib import Path

import numpy as np

from mq8_data import digest, dump
from mq61_score import array
from mq77_inputs import load, seal
from mq77_policy import require
from mq123_frozen import TABLE
from mq123_inputs import SELECTED
from mq132_score import frozen
from mq132_select import PARTS

PLAN = Path(__file__).resolve().parents[1]/"reports/mq133_ablation/protocol.md"
PRIOR = "bfb1f1fad885e587a4ff08e8b444d93939bd3e091087982508ff8d433c465d17"
BITS = (1, 2, 4, 8)
ROUTES = ("geometry", "depth", "single", "restored")
NAMES = tuple("".join(k for k, b in zip("GDSR", BITS) if m & b) or "L" for m in range(16))
same = np.testing.assert_array_equal


def freeze(routes, left, full):
    require(left.shape == full.shape == (len(routes), 2) and
            np.isin([left, full], (-1, 1)).all(), "unknown or missing vote")
    require(np.isin(routes, ROUTES+("original", "direct")).all(), "unknown route")
    switch = sum(b*(routes == k) for b, k in zip(BITS, ROUTES))
    same(left[switch == 0], full[switch == 0])
    use = (switch[:, None] & np.arange(16)) != 0
    votes = np.where(use[..., None], full[:, None], left[:, None])
    same(votes[:, 0], left)
    same(votes[:, -1], full)
    return switch, votes


def cost_vector(row, fee, kind):
    require((row["i"], row["sha"], row["part"]) == (fee["i"], fee["sha"], fee["part"]),
            "wrong cost row")
    if kind in ROUTES[:3]:
        return [0, 0, 0]
    entry = fee["costs"][kind]
    require(all(len(entry[k]) == 2 and all(type(x) is int and x > 0 for x in entry[k])
                for k in ("q4", "q8")), "two positive charges")
    return [2, sum(entry["q4"]), sum(entry["q8"])]


def prices(source, d, switch):
    seal(source/"selected", SELECTED)
    history = load(source/"selected/rows.json")
    token_rows = load(source/"tokenwork/table.json", TABLE)["rows"]
    rows = {r["i"]: r for r in history}
    fees = {r["i"]: r for r in token_rows}
    require(len(rows) == len(history) == len(fees) == len(token_rows) == 609 and
            set(rows) == set(fees) == set(d["ids"]), "alignment")
    low, high, tools = [], [], []
    for i, sha, p, route in zip(d["ids"], d["sha"], d["part"], d["route"], strict=True):
        row = rows[i]
        require((row["sha"], row["part"]) == (sha, p), "wrong roster")
        require(row["kind"] == route or (row["kind"], route, p) == ("single", "geometry", "leg"),
                "route drift")
        low.append(cost_vector(row, fees[i], "original" if row["h"] else "direct"))
        high.append(cost_vector(row, fees[i], route))
        u = row["use"]
        tools.append([1, u["depth"], int(u["detector"] > 0), u["detector"], u["crop"]])
    active = (switch[:, None] & np.arange(16)) != 0
    cost = np.where(active[..., None], np.array(high)[:, None], np.array(low)[:, None])
    on = np.array([[1, bool(m & 2), *([bool(m & 8)]*3)] for m in range(16)])
    return np.concatenate([cost, np.array(tools)[:, None]*on], axis=-1)


def ledger(d, values, costs):
    names = ("inputs", "q4", "q8", "frame_poses", "depth_views", "detection_images",
             "detection_categories", "crop_poses")
    panels = dict(all=np.ones(len(values), bool), **{k: d["part"] == k for k in PARTS})
    result = {}
    for key, ix in panels.items():
        total = costs[ix].sum(0)
        delta = total[list(BITS)]-total[0]
        same(total, [total[0]+sum((v for b, v in zip(BITS, delta) if m & b), start=0) for m in range(16)])
        result[key] = {k: dict(**dict(zip(names, total[j].tolist())),
                           changes=(values[ix, j] != values[ix, 0]).sum(0).tolist())
                       for j, k in enumerate(NAMES)}
    return result


def version():
    return dict(mq132=PRIOR, fees=TABLE, routes=SELECTED, plan=digest(PLAN), code=digest(Path(__file__)))


def read_locked(previous, root, pin):
    meta = seal(root, pin)
    require(meta["version"] == version(), "lock version")
    d, v = frozen(previous, PRIOR)
    locked = array(root/"votes.npz")
    same(locked["ids"], d["ids"])
    bit, votes = freeze(d["route"], v["L"], v["M"])
    same(bit, locked["switch"])
    same(votes, locked["votes"])
    return d, locked


def main(source, previous, out):
    d, v = frozen(previous, PRIOR)
    switch, votes = freeze(d["route"], v["L"], v["M"])
    same([sum(switch == b) for b in BITS], [150, 64, 83, 23])
    fees = prices(source, d, switch)
    book = ledger(d, votes, fees)
    base, full = book["all"]["L"], book["all"]["GDSR"]
    require(base["inputs"] == 1218 and full["inputs"] == 624, "request count")
    old = load(previous/"blind/calls.json")
    same([full["q4"], full["q8"]], old["M"]["tokens"])
    out.mkdir()
    np.savez(out/"votes.npz", ids=d["ids"], votes=votes, switch=switch, fees=fees)
    dump(out/"costs.json", book)
    dump(out/"seal.json", dict(version=version(), files={f: digest(out/f) for f in ("votes.npz", "costs.json")}))
    print(base, full, digest(out/"seal.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs=3, type=Path)
    main(*parser.parse_args().paths)
