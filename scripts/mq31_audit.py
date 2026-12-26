"""Run the MQ31 no-answer marker audit.

python -B scripts/mq31_audit.py MQ16 MQ8 HALPE_DIR NEW
Writes local input manifests, counts, source pins and a signed file inventory.
"""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

from mq8_data import checked, digest, dump, IMAGES, pair
from mq16_fit import require
from mq23_join import training, PINS
from mq23_transfer import verify, PREDICTIONS
from mq30_data import plan, tags, SEED
from mq31_chains import (PARTS, extract, locate, select, order, separate,
                         endpoints, side_margin, prompt, views)


def inputs(source, out):
    rows, idx, _, _ = plan(source)
    summary = defaultdict(Counter)
    with (out/"images.jsonl").open("x") as images, (out/"actions.jsonl").open("x") as jobs:
        for i, (r, j) in enumerate(zip(rows, idx)):
            p = j["part"]
            if p not in PARTS:
                continue
            path = IMAGES/"images"/r["name"]
            require(digest(path) == r["sha"], "image hash")
            with Image.open(path) as im:
                size = im.size
                im.verify()
            q = r["question"]
            prompt(q, p)
            cue = bool(tags(q) & {"person_position", "attire"})
            summary[p]["n"] += 1
            summary[p]["subject_cue"] += cue
            print(json.dumps(dict(name=r["name"], sha=r["sha"], size=size, index=i)), file=images)
            print(json.dumps(dict(question=q, part=p)), file=jobs)
    require([summary[k]["n"] for k in PARTS] == [245, 124], "target counts")
    return summary


def probe(archive):
    verify(archive, PREDICTIONS)
    poses, areas = [checked(archive, f+".jsonl", "pose.seal.json") for f in ("teacher", "regions")]
    require(len(poses) == len(areas) == 264, "archive")
    counts = Counter()
    for r, a in zip(poses, areas):
        w, h = r["size"]
        pts = r["joints"]
        require(r["id"] == a["id"] and r["evidence_verified"] is False and
                pair(pts, w, h) == (a["points"], r["left_index"]), "hand mismatch")
        counts["hand"] += bool(a["points"])
        body = extract(pts, (w, h), "coco133")
        # Continuous reflection maps x=0 to w. Test on valid points directly.
        flip = {k: tuple((w-p[0], p[1]) if p else None for p in v) for k, v in body.items()}
        counts["ankle"] += separate(body["ankle"], (w, h))
        for part in PARTS:
            for method in ("middle", "margin"):
                # One hypothetical subject. No actual raw scene is marked as resolved.
                xy, m = locate([body], (w, h), part, method, resolved=True)
                fx, fm = locate([flip], (w, h), part, method, resolved=True)
                require(bool(xy) == bool(fx), "flip availability")
                if xy:
                    require(m["left_index"] != fm["left_index"] and
                            m["fraction"] == fm["fraction"] and
                            all(math.dist((w-x, y), f) < 1e-7 for (x, y), f in zip(xy, fx[::-1])),
                            "flip order")
                    counts[part+"_"+method] += 1
                    white = Image.new("RGB", (w, h), "white")
                    outputs = list(views(white, "Which "+part+" is lifted?", part, xy))
                    require([o[2] for o in outputs] == [0, 1] and outputs[0][1] == outputs[1][1]
                            and outputs[0][0].tobytes() != outputs[1][0].tobytes(), "color swap")
                    counts["rendered"] += 2
    require([counts[k] for k in ("hand", "ankle", "foot_middle", "leg_middle")] ==
            [200, 83, 61, 84], "MQ30 archived coverage")
    return counts


def interval(photos):
    """Sample filenames, not independent people. Pool identical (gain,n) bins."""
    if not photos:
        return None
    bins = Counter((sum(group), len(group)) for group in photos.values())
    gains, sizes = np.asarray(sorted(bins)).T
    p = np.array([bins[k] for k in sorted(bins)])/len(photos)
    draws = np.random.default_rng(SEED).multinomial(len(photos), p, size=10000)
    d = (draws @ gains)/(draws @ sizes)
    return dict(photos=len(photos), ci95=np.quantile(d, [.025, .975]).tolist(),
                equal_photo=float(p @ (gains/sizes)))


def examine(body, size, part, stats):
    start, end = endpoints(body, part)
    status = order(start, end)
    stats["n"] += 1
    stats[status] += 1
    ankle, mid, best = results = [select(body, size, part, k)
                                  for k in ("ankle", "middle", "margin")]
    for key, r in zip(("ankle", "middle", "margin"), results):
        stats[key] += r is not None
    if best:
        stats["ratio_"+str(best[1])] += 1
        stats["margin_positive"] += best[2] > 1e-9
    if not mid:
        return None
    require(best and best[2] >= mid[2]-1e-9, "margin regressed")
    stats["fraction_changed"] += mid[1] != best[1]
    stats["crossed_mid"] += status == "reverse"
    if ankle:
        stats["common"] += 1
        for key, r in zip(("ankle", "middle", "margin"), results):
            stats["positive_"+key] += r[2] > 1e-9
        for key, r in (("mid", mid), ("best", best)):
            stats["order_diff_"+key] += ((ankle[0][0][0] < ankle[0][1][0]) !=
                                        (r[0][0][0] < r[0][1][0]))
    other = body["ankle" if part == "foot" else "hip"]
    if not all(other):
        return None
    a, b = [side_margin(r[0], other) > 1e-9 for r in (mid, best)]
    return a, b, status


def halpe(folder):
    path = folder/"halpe_train_v1.json"
    require(digest(path) == PINS[path.name], "Halpe revision")
    data = json.loads(path.read_bytes())
    images = {r["id"]: r for r in data["images"]}
    names = Counter(training(r["file_name"]) for r in images.values())
    require(len(names) == 36120 and len(images) == len(data["annotations"]) == 41712 and
            set(images) == {r["image_id"] for r in data["annotations"]}, "Halpe population")
    counts = {part: Counter() for part in PARTS}
    compare, by_file = defaultdict(Counter), defaultdict(lambda: defaultdict(list))
    for r in data["annotations"]:
        im = images[r["image_id"]]
        name = im["file_name"]
        size = im["width"], im["height"]
        k = r["keypoints"]
        require(im["source"] == "hico" and len(k) == 408 and not r["iscrowd"], "pose layout")
        body = extract([k[i:i+3] for i in range(0, 408, 3)], size, "halpe136")
        for part in PARTS:
            res = examine(body, size, part, counts[part])
            if res is None:
                continue
            a, b, status = res
            groups = [part, part+"_"+status, part+("_single" if names[name] == 1 else "_multi")]
            for group in groups:
                compare[group].update(n=1, middle=int(a), margin=int(b),
                                      gain=int(b and not a), loss=int(a and not b))
                by_file[group][name].append(int(b)-int(a))
    rows = {k: dict(v, **interval(by_file[k])) for k, v in compare.items()}
    return dict(geometry=counts, held_out=rows, photos=len(names), single=sum(v == 1 for v in names.values()),
                supported=all(rows[p]["ci95"][0] > 0 for p in PARTS))


def run(source, archive, folder, out):
    out.mkdir()
    targets = inputs(source, out)
    old = probe(archive)
    print("target", targets, "archived", old, flush=True)
    report = halpe(folder)
    report.update(targets=targets, archive=old, seed=SEED, halpe_sha=PINS["halpe_train_v1.json"])
    dump(out/"summary.json", report)
    dump(out/"seal.json", dict(files={p.name: digest(p) for p in out.iterdir()},
                               scripts={p.name: digest(p) for p in Path(__file__).parent.glob("mq31*.py")},
                               mq16=digest(source/"plan/seal.json"), mq8=digest(archive/"pose.seal.json"),
                               protocol=digest(Path("reports/mq31_chains/protocol.md"))))
    for part in PARTS:
        print(part, report["held_out"][part])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for param in ("source", "archive", "folder", "out"):
        parser.add_argument(param, type=Path)
    run(**vars(parser.parse_args()))
