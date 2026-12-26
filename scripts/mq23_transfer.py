"""Transfer frozen Halpe arm readouts to MQ8 train predictions without QA gold.

Usage: python -B scripts/mq23_transfer.py MAIN MQ8 MQ16_PLAN NEW.
Creates sealed local predictions. Only mq23_score.py may open train answers.
"""
import argparse
import json
from pathlib import Path

from mq8_data import POSE_SHA, checked, digest, dump, candidate, pair
from mq8_read import read_scores, teacher
from mq23_hands import code, mirror
from mq23_arms import geometry, predict
from mq23_join import PINS

PREDICTIONS = {
    "inputs.seal.json": "873fa142e7bb0a5e65b1f9fd673988be291e62cf71c977e45fb9d905a5f78260",
    "pose.seal.json": "06c548f1481ddc044f534a7e72de931de64def4756dc12ec112b7b8d33e7f02a",
    "q4/seal.json": "cf8455fdcfb51a5ab9071a99522040a11f8fe83b06ec832da4ebbb13e6d4b183",
    "q8/seal.json": "8766accc9cca92eb6640cd945bf0294321a26dbb18c7a163eb402614517ccb28",
}


def verify(root, pins):
    if {name: digest(root/name) for name in pins} != pins:
        raise ValueError("archive differs")


def load_fit(main):
    verify(main, json.loads((main/"seal.json").read_bytes())["files"])
    model = json.loads((main/"summary.json").read_bytes())
    if model["code"] != code() or model["offset"] != 0 or model["inputs"] != PINS:
        raise ValueError("unexpected fit")
    return model["coefficients"]


def arm_features(row, region):
    assert row["id"] == region["id"] and row["evidence_verified"] is False
    joints, (w, h) = row["joints"], row["size"]
    points, left = pair(joints, w, h)
    assert len(joints) == 133 and points == region["points"] and left == row["left_index"]
    if left is None:
        return None
    proxy = [candidate(joints, k, w, h) for k in (0, 1)]
    pts, order, feat = geometry(joints, w, h, proxy)
    assert pts == points and order == left
    return feat


def combine(native, covered, act, ids):
    output = {"original": int(native)}
    output.update({k: int(act ^ side) if covered else int(native) for k, side in ids.items()})
    return output


def sources():
    return {p.name: digest(p) for p in (Path(__file__), Path(__file__).with_name("mq8_read.py"))}


def run(main, archive, plan, new):
    if not __debug__:
        raise RuntimeError("run without -O")
    b = load_fit(main)
    verify(archive, PREDICTIONS)
    assert json.loads((archive/"pose.seal.json").read_bytes())["weight"] == POSE_SHA
    hand, held = mirror(plan)
    labels, regions = [checked(archive, name, "pose.seal.json") for name in
                       ("teacher.jsonl", "regions.jsonl")]
    features = [arm_features(r, p) for r, p in zip(labels, regions)]
    new.mkdir(parents=True, exist_ok=False)
    seals = {}
    for branch in ("q4", "q8"):
        rows, mask, options, _, colors = read_scores(archive, archive/branch)
        z = teacher(archive, [r["id"] for r in rows], mask)
        act, vlm = (colors.mean(axis=2) > 0).astype(int).T
        assert len(features) == len(rows) == len({r["group"] for r in rows}) == 264
        assert mask.sum() == 200
        filename = branch+".jsonl"
        with (new/filename).open("x") as f:
            for i, r in enumerate(rows):
                if r["id"] in hand:
                    assert all(r[k] == hand[r["id"]][k] for k in ("sha", "question"))
                ids = dict(**predict(features[i], b), pretrained=int(vlm[i]), hard_tool=int(z[i]))
                pred = combine(options[i, 0], mask[i], act[i], ids)
                item = dict(id=r["id"], held=r["id"] in held, covered=bool(mask[i]),
                            core=features[i] is not None, prediction=pred)
                print(json.dumps(item, sort_keys=True), file=f)
        seals[filename] = digest(new/filename)
    dump(new/"seal.json", dict(files=seals, model=digest(main/"summary.json"),
                                inputs=PREDICTIONS, code=sources()))
    print("sealed", seals, "core", sum(f is not None for f in features))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("main", "archive", "plan", "new"):
        cli.add_argument(k, type=Path)
    run(**vars(cli.parse_args()))
