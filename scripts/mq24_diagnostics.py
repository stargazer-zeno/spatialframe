"""Count cancellations on MQ23 identities and check MQ8 pose coverage.

Run python -B scripts/mq24_diagnostics.py INPUT FIT MQ23 MQ16_PLAN MQ8 NEW.json.
Only train geometry, questions and sealed predictions are read. This does not
measure the quality of object detection or grade any MirrorQA answer.
"""
import argparse
from collections import Counter
import math
from pathlib import Path

from mq8_data import checked, digest, dump, pair
from mq23_hands import mirror
from mq23_transfer import PREDICTIONS, verify
from mq24_data import candidates, names, PROTOCOL, SEALS
from mq24_score import read_case, validate


def coverage(k, w, h, left):
    """Repack the RTMW 133 layout for the same geometric checks as Halpe 136."""
    if len(k) != 133 or not all(math.isfinite(t) for pt in k for t in pt):
        raise ValueError("unexpected RTMW layout")
    prep = [[x, y, 2 if c >= .5 else 0] for x, y, c in k]
    out = Counter(eligible=1)
    for x, y, c in prep[9:11]:
        if c != 2 or not (0 <= x < w and 0 <= y < h):
            out["bad_wrist"] += 1
            return out
    a, b = [r[:2] for r in prep[9:11]]
    if a[0] == b[0] or math.dist(a, b) < max(8., .035*min(w, h)):
        out["too_close"] += 1
        return out
    z = int(a[0] > b[0])
    vals = [v for point in prep[:91]+[[0, 0, 0]]*3+prep[91:] for v in point]
    _, axis, fingers, _ = candidates(vals, [w, h], z)
    out.update(wrists=1, reordered=int(left != z), arm=int(axis), fingers=int(fingers),
               both=int(axis and fingers))
    return out


def readiness(archive, plan, vocab):
    verify(archive, {k: v for k, v in PREDICTIONS.items() if "/" not in k})
    hand, held = mirror(plan)
    region, tool = [checked(archive, k, "pose.seal.json") for k in ("regions.jsonl", "teacher.jsonl")]
    public = checked(archive, "public.jsonl", "inputs.seal.json")
    assert len(public) == len(region) == len(tool) == 264
    counts = Counter()
    for q, r, t in zip(public, region, tool):
        assert q["id"] == r["id"] == t["id"] and t["evidence_verified"] is False
        if q["id"] not in held:
            continue
        assert all(q[k] == hand[q["id"]][k] for k in ("question", "sha"))
        counts["shared"] += 1
        if len(names(q["question"], vocab)) != 1:
            continue
        counts["single"] += 1
        pts, left = pair(t["joints"], *t["size"])
        assert pts == r["points"] and left == t["left_index"]
        if left is not None:
            counts.update(coverage(t["joints"], *t["size"], left))
    assert (counts["shared"], counts["single"], counts["eligible"]) == (177, 90, 66)
    return counts


def cancellation(rows, pred, poses):
    result = {k: Counter() for k in ("WAF", "W", "center")}
    for r, p in zip(rows, pred):
        pose = poses[r["person"]]
        assert r["photo"] == pose["photo"] and r["side"] ^ pose["left"] == r["target"]
        if pose["feat"] is None:
            continue
        z = pose["pred"]["body_bal"]
        for key, tally in result.items():
            choice = p[key]
            answered = choice in (0, 1)
            correct = choice == r["target"]
            identity = z == pose["left"]
            tally.update(n=1, location=int(correct), identity=int(identity),
                         both=int(correct and identity),
                         cancelled=int(answered and not correct and not identity),
                         answer=int(answered and (choice ^ z) == r["side"]),
                         ties=int(not answered))
    for c in result.values():
        assert c["both"] + c["cancelled"] == c["answer"]
    return result


def run(data, fit, old, plan, archive, output):
    validate(data, fit)
    rows, pred, _ = read_case(data, fit, "photo")
    verify(old/"main", {"seal.json": SEALS["main"]})
    poses = {p["person"]: p for p in checked(old/"main", "people.jsonl", "seal.json")}
    details = cancellation(rows, pred, poses)
    assert details["center"] == Counter(n=2289, location=1904, identity=1775, both=1489,
                                        cancelled=99, answer=1588)
    mirror_counts = readiness(archive, plan, {r["name"] for r in rows})
    dump(output, dict(photo=details, mirror=mirror_counts, code=digest(Path(__file__)),
                      protocol=digest(PROTOCOL.with_name("diagnostics.md"))))
    print(details)
    print(mirror_counts)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "fit", "old", "plan", "archive", "output"):
        cli.add_argument(k, type=Path)
    run(**vars(cli.parse_args()))
