"""Seal MQ135 choices, actual pose requests and full model inputs before scoring.

python -B scripts/mq135_lock.py MQ132 MQ134 RUN SELECTION_SHA
All prediction arrays are private. Publish only the aggregate budget.
"""
import argparse
from pathlib import Path

import numpy as np

from mq8_data import digest, dump
from mq61_score import array
from mq77_inputs import seal
from mq77_policy import require
from mq134_score import sealed as previous
import mq135_select as sel

LAST = "7d63d3d3eff93117d060d7740d811745ccb3c991a48c5673956e1190b1ed23bd"
ARMS = ("M", *sel.ARMS)
MAIN = ("QG", "AG", "QH", "AH")
same = np.testing.assert_array_equal


def inputs(prior, last, root, pin):
    meta = seal(root/"selected", pin)
    require(meta["code"] == digest(Path(sel.__file__)) and meta["prior"] == sel.PRIOR
            and meta["policy"] == digest(Path(sel.policy.__file__)) and meta["plan"] == digest(sel.PLAN),
            "selection version")
    d, pred, _ = previous(prior, last, LAST)
    z = array(root/"selected/observations.npz")
    same(z["ids"], d["ids"])
    same(z["QG"], d["vote"])
    return d, pred, z


def dispatch(arm, single, allowed, q, a, request):
    """Request at most the intended pose, plus any distinct fallback pose.

    The baseline recovery path inspects q even if no pair is ultimately found.
    Unsupported actions bypass the alternative pose in the matched comparison.
    """
    require(arm in sel.ARMS and q != 0 and a != 0, "policy or frame index")
    independent = arm.endswith("F")
    scan = independent or allowed or not single
    want = (independent or allowed) and q > 0
    chosen = (q if arm[0] == "Q" else a) if want else -1
    poses = set()
    vote = 0
    if chosen > 0:
        poses.add(chosen)
        vote = request(chosen)
        require(vote in (-1, 0, 1), "vote")
    if not vote and not single and q > 0:
        poses.add(q)
    return vote, scan, sorted(poses)


def process(d, z, base, charges):
    fees = {"M": charges.copy()}
    votes = {"M": base.copy()}
    requests = {}
    for arm in sel.ARMS:
        out, bill = base.copy(), charges.copy()
        asked = np.full((len(base), 2), -1, int)
        for i in np.flatnonzero(d["eligible"]):
            q, a = d["index"][i], z["area"][i]
            def read(person):
                require(person == (q if arm[0] == "Q" else a), "wrong box requested")
                return z[arm][i]
            vote, scan, boxes = dispatch(arm, d["route"][i] == "single", d["allowed"][i], q, a, read)
            if arm in MAIN:
                require(len(boxes) <= 1, "second pose needed in matched comparison")
            require(vote == z[arm][i], "unpaid measurement")
            asked[i, :len(boxes)] = boxes
            bill[i, 5:] = [int(scan), d["categories"][i] if scan else 0, len(boxes)]
            if vote:
                out[i] = vote
                bill[i, :3] = 0
        require(np.isin(out, [-1, 1]).all(), "unexpected abstention")
        fees[arm], votes[arm], requests[arm] = bill, out, asked
    return votes, fees, requests


def summarize(votes, fees, mask):
    keys = ("inputs", "q4", "q8", "frame_poses", "depth_views", "detection_images",
            "detection_categories", "crop_poses")
    return {k: dict(**dict(zip(keys, v[mask].sum(0).tolist())),
                    second_pose=int((v[mask, -1] > 1).sum()),
                    changes_M=(votes[k][mask] != votes["M"][mask]).sum(0).tolist(),
                    changes_QG=(votes[k][mask] != votes["QG"][mask]).sum(0).tolist())
            for k, v in fees.items()}


def main(prior, last, root, pin):
    d, pred, z = inputs(prior, last, root, pin)
    old = array(last/"blind/charges.npz")
    votes, fees, poses = process(d, z, pred["M"], old["M"])
    same(votes["QG"], pred["G"])
    same(fees["QG"], old["G"])
    for k in MAIN:
        same(fees[k][:, 3:], fees["QG"][:, 3:])
    scopes = sel.scopes(d, z)
    book = {k: summarize(votes, fees, m) for k, m in dict(all=d["ids"] >= 0, eligible=d["eligible"],
            different=scopes["different"], q_support=d["active"]).items()}
    out = root/"blind"
    out.mkdir()
    np.savez(out/"votes.npz", ids=d["ids"], **votes)
    np.savez(out/"costs.npz", **fees)
    np.savez(out/"poses.npz", **poses)
    dump(out/"budget.json", book)
    dump(out/"seal.json", dict(last=LAST, selected=pin, code=digest(Path(__file__)),
         files={k: digest(out/k) for k in ("votes.npz", "costs.npz", "poses.npz", "budget.json")}))
    for k, row in book["all"].items():
        print(k, row)
    print(digest(out/"seal.json"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("paths", nargs=3, type=Path)
    cli.add_argument("pin")
    args = cli.parse_args()
    main(*args.paths, args.pin)
