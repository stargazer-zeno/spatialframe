"""Lock MQ124 geometry and coverage without model scores or training outcomes.

python -B scripts/mq124_inputs.py MQ16 MQ8 MQ33 MQ69 MQ72 NEW
Only coverage.json is aggregate. Rows, input shapes and identifiers stay private.
"""
import argparse
from collections import Counter
from pathlib import Path
import numpy as np
from mq8_data import checked, digest, dump, read
from mq23_transfer import verify, PREDICTIONS
from mq30_data import plan, components
from mq61_score import array
from mq72_agent import execute
from mq72_observe import PARTS
from mq77_inputs import seal
from mq77_policy import require
from mq101_audit import PINS
from mq105_prepare import SOURCES
from mq122_audit import OBS
from mq122_policy import centers
import mq124_policy as policy

PLAN = Path(__file__).resolve().parents[1]/"reports/mq124_measure/protocol.md"
ARMS = ("M", "H", "W")
same = np.testing.assert_array_equal


def coverage(d, take):
    accept = take & (d["M"] != 0)
    return dict(n=int(take.sum()), groups=len(set(d["group"][take])),
                reasons=dict(Counter(d["reason"][take])), accepted_groups=len(set(d["group"][accept])),
                accepted_codes=dict(Counter(d["code"][accept])),
                controls={k: dict(available=int(sum(accept & (d[k] != 0))),
                                  differs=int(sum(accept & (d[k] != 0) & (d[k] != d["M"]))))
                          for k in ("H", "W")})


def report(d):
    dual = d["h"] != 0
    support = d["M"] != 0
    return dict(dual=coverage(d, dual), gap=coverage(d, ~dual),
                gap_by_part={p: coverage(d, ~dual & (d["part"] == p)) for p in PARTS},
                gap_by_complete={str(j): coverage(d, ~dual & (d["complete"] == j)) for j in range(3)},
                gap_by_code={k: coverage(d, ~dual & (d["code"] == k)) for k in sorted(set(d["code"][~dual]))},
                count_by_part={p: int(sum(dual & support & (d["part"] == p))) for p in PARTS})


def main(source, hand, lower, body, prior, out):
    public, idx, _, parts = plan(source)
    verify(hand, {k: PREDICTIONS[k] for k in ("pose.seal.json", "inputs.seal.json")})
    images = {r["id"]: r["sha"] for r in checked(hand, "public.jsonl", "inputs.seal.json")}
    poses = {r["id"]: r for r in checked(hand, "teacher.jsonl", "pose.seal.json")}
    seal(lower/"data", SOURCES["lower"])
    legs = {r["sha"]: r for r in read(lower/"data/raw.jsonl")}
    seal(body/"data", PINS["body"])
    d = array(body/"data/meta.npz")
    seal(prior/"observe", OBS)
    old = array(prior/"observe/bank.npz")
    ids = d["ids"]
    same(d["group"], components(public, idx)[ids])
    same(d["part"], parts[ids])
    same([public[i]["question"] for i in ids], old["text"])
    for key in ("group", "part"):
        same(d[key], old[key])
    d["sha"] = np.array([public[i]["sha"] for i in ids])
    require(len(ids) == len(set(d["sha"])) == 609 and len(legs) == 369, "inventory")
    observed = []
    for n, i in enumerate(ids):
        sha, part = d["sha"][n], d["part"][n]
        if part == "hand":
            key = idx[i]["id"]
            require(images[key] == sha, "hand")
            pts, size = poses[key]["joints"], poses[key]["size"]
        else:
            raw = legs[sha]
            require(raw["boxes"][0][:2] == [0, 0], "full frame")
            pts, size = raw["joints"][0], raw["boxes"][0][2:]
        code, obs, complete, reason, votes = policy.observe(public[i]["question"], pts, size)
        h = old["h"][n]
        require(bool(centers(pts, size, part)) == bool(h), "legacy support")
        if h:
            require(complete == 2, "incomplete pair")
            same(obs[::int(h)], old["tools"][n])
            require(votes[0] == int(h)*execute(code, old["tools"][n], strict=True), "legacy vote")
        observed.append((code, complete, reason, votes, obs))
    code, complete, reason, votes, obs = map(np.asarray, zip(*observed, strict=True))
    d.update(code=code, complete=complete, reason=reason, obs=obs, h=old["h"])
    d.update(dict(zip(ARMS, votes.T, strict=True)))
    require(sum(d["h"] != 0) == 435 and sum((d["h"] != 0) & (d["M"] != 0)) == 148, "reference")
    result = report(d)
    out.mkdir()
    np.savez(out/"measures.npz", **d)
    dump(out/"coverage.json", result)
    dump(out/"seal.json", dict(plan=digest(PLAN), policy=digest(Path(policy.__file__)),
         code=digest(Path(__file__)), files={k: digest(out/k) for k in ("coverage.json", "measures.npz")}))
    print("435 pose pairs matched", result["count_by_part"])
    print("174 gaps", result["gap"], digest(out/"seal.json"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("paths", nargs=6, type=Path)
    main(*cli.parse_args().paths)
