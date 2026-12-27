"""Test two body-side proxies on pinned public training annotations, CPU only.

python -B scripts/mq73_external.py HAKE HALPE MQ57 MQ60 NEW
Write anonymous summary.json plus private rows.json with conditional evidence.
"""
import argparse
from collections import defaultdict, Counter
from pathlib import Path
import json
import tarfile
import numpy as np

from mq8_data import digest, dump
from mq16_fit import load, require
from mq23_join import PINS, MEMBER, training, valid, match
from mq57_panel import mirror
from mq60_panel import META
from mq69_data import PHOTOS

TASKS = ("raise", "kick")
SEED = 20261227


def index(first, second):
    path = first/"hico_meta.json"
    require(digest(path) == META, "metadata")
    files = {training(Path(r["rfilename"]).name): r["lfs"]["sha256"]
             for r in load(path)["siblings"] if r["rfilename"].endswith(".jpg")}
    require(len(files) == 38118, "image index")
    prior = {}
    for folder, pin in zip((first, second), PHOTOS, strict=True):
        views = folder/"blind/views.json"
        require(digest(views) == pin, "previous panel")
        for r in load(views):
            name = training(Path(r["image"]).name)
            require(files[name] == r["sha"], "photo identity")
            prior[name] = r["sha"]
    require(len(set(prior.values())) == len(prior) == 354, "previous photo count")
    other = mirror()
    return files, prior, {r["sha256"] for r in other}, {Path(r["image"]).name for r in other}


def people(path):
    data = load(path)
    images = {im["id"]: im for im in data["images"]}
    require(len(images) == len(data["annotations"]) == 41712, "pose records")
    by_photo = defaultdict(list)
    for a in data["annotations"]:
        im = images[a["image_id"]]
        require(im["source"] == "hico" and not a["iscrowd"], "pose source")
        name = training(im["file_name"])
        x, y, dx, dy = a["bbox"]
        pts = np.array(a["keypoints"]).reshape(136, 3)[:17].copy()
        by_photo[name].append(dict(person=a["id"], size=(im["width"], im["height"]),
                                    box=(x, y, x+dx, y+dy), pts=pts))
    return by_photo


def tools(task, pts, size, ball=None):
    """Return signed left-minus-right differences. Positive selects anatomical right."""
    def pair(i):
        p = pts[i:i+2]
        if np.all((p[:, 2] == 2) & (p[:, :2] >= 0).all(1) & (p[:, :2] < size).all(1)):
            return p[:, :2].astype(float)
        return None

    def height(i):
        a = pair(i)
        return None if a is None else float(a[0, 1]-a[1, 1])

    if task == "raise":
        return height(9), height(7)
    require(task == "kick" and valid(ball, *size), "kick target")
    a = pair(15)
    if a is None:
        return None, None
    center = np.array(ball).reshape(2, 2).mean(0)
    d = np.linalg.norm(a-center, axis=1)
    return float(d[0]-d[1]), height(15)


def records(task, labels, poses, count):
    grouped = {}
    ids, state = ({6: 1, 9: -1}, 25) if task == "raise" else ({0: 1, 3: -1}, 7)
    for r in labels:
        if task == "kick" and r["hoi_id"] != 496:
            continue
        sides = {ids[a["human_part"]] for a in r.get("action_labels", ())
                 if a["human_part"] in ids and a["partstate"] == state}
        if not sides:
            continue
        count["target_labels"] += 1
        size = (r["width"], r["height"])
        box = r["human_bbox"]
        p = match(box, size, poses) if valid(box, *size) else "invalid_human"
        if isinstance(p, str):
            count[p] += 1
            continue
        count["matched_labels"] += 1
        _, side_set, balls = grouped.setdefault(p["person"], (p, set(), set()))
        side_set.update(sides)
        if task == "kick":
            balls.add(tuple(r["object_bbox"]))
    count["people"] += len(grouped)
    for pid, (p, sides, balls) in grouped.items():
        if len(sides) != 1:
            count["bilateral"] += 1
            continue
        if len(balls) > 1:
            count["ball_conflict"] += 1
            continue
        ball = next(iter(balls), None)
        if ball and not valid(ball, *p["size"]):
            count["invalid_ball"] += 1
            continue
        main, control = tools(task, p["pts"], p["size"], ball)
        count["eligible"] += 1
        yield dict(person=pid, side=next(iter(sides)), main=main, control=control, ball=ball)


def paired(rows):
    common = [r for r in rows if r["main"] is not None and r["control"] is not None]
    available = {}
    for k in ("main", "control"):
        sub = [r for r in rows if r[k] is not None]
        available[k+"_available"] = dict(n=len(sub), hits=sum(r[k]*r["side"] > 0 for r in sub),
                                         ties=sum(r[k] == 0 for r in sub))
    if not common:
        return dict(n=0, photos=0, pp=None, ci=None, **available)
    photo, idx = np.unique([r["sha"] for r in common], return_inverse=True)
    y, a, b = np.sign([[r[k] for r in common] for k in ("side", "main", "control")])
    good, base = a == y, b == y
    n = len(photo)
    size = np.bincount(idx)
    diff = np.bincount(idx, weights=good.astype(int)-base)
    rng = np.random.default_rng(SEED)
    draws = []
    for _ in range(50):
        j = rng.integers(n, size=(200, n))
        draws.extend(100*diff[j].sum(1)/size[j].sum(1))
    out = dict(n=len(y), photos=n, gain=int(sum(good & ~base)), harm=int(sum(base & ~good)),
               agree=int(sum(a == b)), disagree=int(sum(a != b)),
               both_correct=int(sum(good & base)), neither=int(sum(~good & ~base)),
               opposite=int(sum(a*b < 0)), tie_any=int(sum(a*b == 0)),
               pp=float(100*sum(diff)/len(y)), ci=np.percentile(draws, [2.5, 97.5]).tolist())
    for label, mask in (("all", y != 0), ("left", y < 0), ("right", y > 0)):
        out[label] = dict(n=int(sum(mask)), main=int(sum(good & mask)), control=int(sum(base & mask)),
                          main_ties=int(sum(mask & (a == 0))), control_ties=int(sum(mask & (b == 0))))
    out.update(available)
    return out


def run(hake, halpe, first, second, out):
    for name, sha in PINS.items():
        require(digest((halpe if name.startswith("halpe") else hake)/name) == sha, name)
    states = (hake/"Part_State_76.txt").read_text().splitlines()
    require([s for s in states if s.startswith("hand:")][25] == "hand: raise(over head)"
            and [s for s in states if s.startswith("foot:")][7] == "foot: kick"
            and ["496", "sports_ball", "kick"] in [s.split() for s in
                 (hake/"hico_hoi_list.txt").read_text().splitlines()], "ontology")
    files, prior, hashes, names = index(first, second)
    old = set(prior.values())
    poses = people(halpe/"halpe_train_v1.json")
    with tarfile.open(hake/"hico-det-instance-level.tar.gz") as archive:
        data = json.load(archive.extractfile(MEMBER))
    stats = Counter(train_images=len(data), indexed=len(files), prior=len(old),
                    missing=0, previous=0, mirror=0, repeated_sha=0)
    counts = {k: Counter(eligible=0, bilateral=0, ball_conflict=0) for k in TASKS}
    rows = {k: [] for k in TASKS}
    seen = set()
    for name, im in sorted(data.items()):
        require(im["dataset"] == "hico-det" and im["path_prefix"].endswith("/train2015"), "split")
        sha = files.get(training(name))
        if not sha:
            stats["missing"] += 1
            continue
        if name in prior or sha in old:
            stats["previous"] += 1
            continue
        if name in names or sha in hashes:
            stats["mirror"] += 1
            continue
        if sha in seen:
            stats["repeated_sha"] += 1
            continue
        seen.add(sha)
        stats["retained"] += 1
        for k in TASKS:
            for row in records(k, im["labels"], poses.get(name, []), counts[k]):
                rows[k].append(dict(photo=name, sha=sha, **row))
    summary = dict(images=stats, selection=counts, seed=SEED, draws=10000,
                   paired={k: paired(rows[k]) for k in TASKS})
    out.mkdir()
    dump(out/"rows.json", rows)
    dump(out/"summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("hake", "halpe", "first", "second", "out"):
        parser.add_argument(arg, type=Path)
    run(**vars(parser.parse_args()))
