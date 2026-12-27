"""Post-hoc robustness of the pose substitution for MQ74, without fitting.

python -B scripts/mq74_stress.py MQ57 ROOT
Use the common 84 answers. Flip both reference factors together, keep Y fixed.
Reports exact extrema for paired changes in the both-correct count.
"""
import argparse
from pathlib import Path
from mq16_fit import require, load
from mq8_data import dump
from mq23_transfer import verify
from mq58_score import OLD


def delta(row, order):
    """Paired change in grounded hits for pose versus model, given a reference order."""
    target = row["side"] ^ order
    return int(row["action"] == target)*(
        int(row["pose"] == order)-int(row["identity"] == order))


def certify(rows, strict):
    require(len(rows) == len(strict), "masks")
    at = [delta(r, r["left"]) for r in rows]
    alt = [delta(r, 1-r["left"]) for r in rows]
    change = [y-x for x, y in zip(at, alt)]
    base = sum(at)
    require(all(abs(d) <= 1 for d in change), "same action")
    def bounds(mask, k):
        diffs = [d for d, ok in zip(change, mask) if ok]
        return [base-min(k, diffs.count(-1)), base+min(k, diffs.count(1))]
    eligible = [True]*len(at)
    z = {str(k): bounds(eligible, k) for k in (1, 5, 10, len(at))}
    z["outside_strict"] = bounds([not s for s in strict], len(at))
    return dict(base=base, ranges=z,
                flips_to_parity=base if 0 <= base <= change.count(-1) else None)


def run(first, root):
    verify(first/"score", {"seal.json": OLD})
    verify(first/"score", load(first/"score/seal.json")["files"])
    summary = load(root/"final/summary.json")["paths"]
    flags = {r["pos"]: r["strict"] for r in load(root/"final/rows.json") if r["panel"] == 0}
    out = {}
    for k, stats in summary.items():
        rows = [p for p in load(first/"score"/(k+".json")) if p["pose"] >= 0]
        z = certify(rows, [flags[r["i"]] for r in rows])
        require(z["base"] == stats["pose"]["both_right"]-stats["common"]["both_right"], "delta")
        out[k] = z
    print(out)
    dump(root/"stress.json", out)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("first", "root"):
        cli.add_argument(k, type=Path)
    run(**vars(cli.parse_args()))
