"""Prepare MindCube view interventions and independently sealed answer keys.

Usage: python -B scripts/mq14_data.py DATA MQ13 PLAN --split dev|hold
DATA contains raw/MindCube_train.jsonl, MQ13 is the prior run directory, and
PLAN must be new. Only public.jsonl and its seal are needed for inference.
"""
import argparse
from collections import defaultdict
from hashlib import sha256
import io
import json
from pathlib import Path

import mq13_data as old
from mq8_data import checked, digest, dump


MODES = ("full", "gray0", "gray1", "gray2", "gray3",
         "donor0", "donor1", "donor2", "donor3", "allgray", "clear",
         "roll", "roll0", "roll1", "roll2", "roll3",
         "swap", "swap0", "swap1", "swap2", "swap3")
CLEAR = ("Interpret left and right as directions in the room from the specified camera, "
         "using all four views, even if the answer is outside that image.")
PER_GROUP = len(MODES) * len(old.CELLS) + 16


def require(condition, message):
    if not condition:
        raise ValueError(message)


def prior(root):
    """Verify the fixed selection, input rows and label rows before reconstruction."""
    p = root / "plan"
    for table in ("public", "labels"):
        seal = json.loads((p / (table + ".seal.json")).read_bytes())
        require(seal["train"] == old.TRAIN and seal["seed"] == old.SEED
                and seal["code"] == digest(Path(old.__file__)) and seal["n"] == 1536,
                "MQ13 source or configuration mismatch")
    require(seal["files"]["split.json"] == digest(p / "split.json"), "MQ13 split mismatch")
    public = checked(p, "public.jsonl", "public.seal.json")
    labels = checked(p, "labels.jsonl", "labels.seal.json")
    require(len(public) == len(labels) == 1536, "Incomplete MQ13 run")
    return json.loads((p / "split.json").read_bytes()), public, labels


def inventory(source):
    """Identify complete groups from public fields only, preserving MQ13 ordering."""
    require(digest(source) == old.TRAIN, "Training source mismatch")
    groups = defaultdict(dict)
    with source.open("rb") as stream:
        for line in stream:
            row = json.loads(line)
            parsed = old.parse_input({k: row[k] for k in ("id", "question", "images")})
            if parsed is None:
                continue
            key, cell, options = parsed
            require(cell not in groups[key], "Duplicate source cell")
            groups[key][cell] = (row["id"], row["question"].strip(), options)
    complete = {k: t for k, t in groups.items() if set(t) == set(old.CELLS)}
    require(len(complete) == 231, "MQ13 training inventory changed")
    return complete


def selection(groups, frozen, split):
    require(split in ("dev", "hold"), "Unknown split")
    dev, clusters = old.choose(groups)
    require(frozen["clusters"] == clusters and frozen["selected"] == list(map(old.fingerprint, dev)),
            "MQ13 group selection changed")
    if split == "dev":
        return dev, [i // 2 for i in range(len(dev))]
    by_hash = {old.fingerprint(k): k for k in groups}
    selected, ids = [], []
    for part in clusters:
        if part["exposed"]:
            continue
        members = [by_hash[h] for h in part["members"]]
        first = members[0]
        other = next((x for x in members[1:] if old.normal(x[2]) != old.normal(first[2])
                      and Path(x[0][0]).parent != Path(first[0][0]).parent), None)
        cid = len(set(ids))
        for key in (first, other):
            if key is not None:
                selected.append(key)
                ids.append(cid)
    require((len(selected), len(set(ids))) == (17, 10), "Holdout selection changed")
    return selected, ids


def donor_indices(keys, clusters):
    # MQ13's cyclic even shifts. On an odd-sized split, wrapping by n-1
    # can send a question to the other member of its own cluster.
    n = len(keys)
    donor = old.donors(keys)
    if any(clusters[i] == clusters[d] for i, d in enumerate(donor)):
        shifts = [s for s in range(2, n, 2)
                  if all(clusters[i] != clusters[(i+s) % n] for i in range(n))]
        require(shifts, "No cross-cluster cyclic donor")
        shift = min(shifts, key=lambda s: sum(len(set(k[3]) & set(keys[(i+s) % n][3]))
                                              for i, k in enumerate(keys)))
        donor = [(i+shift) % n for i in range(n)]
    return donor


def read_images(data, keys, exclude=()):
    from PIL import Image
    paths = {r["path"] for r in exclude}
    blobs = {r["sha"] for r in exclude}
    pixels = {r["rgb"] for r in exclude}
    images = {}
    root = data.resolve()
    for key in keys:
        sizes = set()
        for rel in key[0]:
            path = data / rel
            require(not Path(rel).is_absolute() and ".." not in Path(rel).parts
                    and path.resolve().is_relative_to(root), "Unsafe image path")
            buf = path.read_bytes()
            with Image.open(io.BytesIO(buf)) as im:
                pic = im.convert("RGB")
                h = sha256(buf).hexdigest()
                rgb = sha256(pic.tobytes()).hexdigest()
                require(rel not in paths and h not in blobs and rgb not in pixels,
                        "Repeated image path, bytes or RGB within/across splits")
                sizes.add(pic.size)
                images[rel] = dict(path=rel, sha=h, rgb=rgb, size=list(pic.size))
            paths.add(rel)
            blobs.add(h)
            pixels.add(rgb)
        require(len(sizes) == 1, "Different image sizes in one group")
    return images


def answers(source, wanted):
    out = {}
    with source.open("rb") as stream:
        for line in stream:
            r = json.loads(line)
            k = r["id"]
            if k in wanted:
                require(k not in out and r["gt_answer"] in list(old.LETTERS), "Invalid training label")
                out[k] = old.LETTERS.index(r["gt_answer"])
    require(set(out) == wanted, "Missing selected training answers")
    return out


def group_rows(i, cluster, key, table, gold, images, donor):
    """Return 21 x 8 four-image contexts then 4 x 4 single-image probes."""
    base = [images[p] for p in key[0]]
    perm = (0, 3, 2, 1) if i % 2 == 0 else (2, 1, 0, 3)
    size = base[0]["size"]

    def codes(opts):
        return [key[3].index(old.normal(x)) for x in opts]

    for mode in MODES:
        swap, roll = mode.startswith("swap"), mode.startswith("roll")
        files = [base[j] for j in perm] if swap else base.copy()
        gray = [0, 1, 2, 3] if mode == "allgray" else []
        if mode[-1].isdigit():
            slot = int(mode[-1])
            if mode.startswith("donor"):
                files[slot] = images[donor[0][slot]]
            else:
                gray = [slot]
        kind = "swap" if swap else "roll" if roll else "full"
        for view, side in old.CELLS:
            rid, question, opts = table[view, side]
            stem = question.partition("? ")[0] + "?"
            if mode == "clear":
                stem += " " + CLEAR
            text = old.transform(stem, opts, kind, perm)
            if mode == "full":
                require(text == question + old.SUFFIX, "Original prompt changed")
            sv = perm[view-1] + 1 if swap else view
            origin, _, choices = table[sv, side]
            value = codes(choices)[gold[origin]]
            order = codes(opts[1:] + opts[:1] if roll else opts)
            yield (dict(paths=files, size=size, gray=gray, prompt=text),
                   dict(group=i, cluster=cluster, mode=mode, original=rid, source=origin,
                        view=view, side=side, source_view=sv, ordered=order, gold=value))

    first = table[old.CELLS[0]][2]
    stem = f"Which option best describes the background directly behind the {key[2]} in this image?"
    for v, image in enumerate(base):
        for rotation in range(4):
            opts = first[rotation:] + first[:rotation]
            options = " ".join(f"{c}. {o}" for c, o in zip(old.LETTERS, opts))
            yield (dict(paths=[image], size=size, gray=[], prompt=stem+" "+options+old.SUFFIX),
                   dict(group=i, cluster=cluster, mode="single", view=v+1, rotation=rotation,
                        ordered=codes(opts), gold=-1))


def match_dev(i, public, labels, old_public, old_labels):
    for mode in ("full", "roll", "swap"):
        a = i * PER_GROUP + MODES.index(mode) * 8
        b = (i * len(old.MODES) + old.MODES.index(mode)) * 8
        for j in range(8):
            current = public[a+j]
            require({k: current[k] for k in ("paths", "prompt")} == old_public[b+j]
                    and labels[a+j] == old_labels[b+j], f"MQ13 row mismatch: {mode} {i} {j}")


def prepare(data, mq13, plan, split):
    if plan.exists():
        raise FileExistsError(plan)
    source = data / "raw/MindCube_train.jsonl"
    frozen, old_public, old_labels = prior(mq13)
    groups = inventory(source)
    keys, ids = selection(groups, frozen, split)
    donors = donor_indices(keys, ids)
    summary = dict(selected=list(map(old.fingerprint, keys)), cluster_ids=ids, donors=donors,
                   shared_words=[len(set(k[3]) & set(keys[d][3])) for k, d in zip(keys, donors)])
    if split == "dev":
        require(all(summary[k] == frozen[k] for k in ("donors", "shared_words")), "MQ13 donor mismatch")
    previous = [r for job in old_public[::48] for r in job["paths"]] if split == "hold" else []
    images = read_images(data, keys, previous)
    wanted = {entry[0] for k in keys for entry in groups[k].values()}
    require(len(wanted) == len(keys)*8, "Duplicate selected question")
    gold = answers(source, wanted)
    public, labels = [], []
    for i, key in enumerate(keys):
        for job, label in group_rows(i, ids[i], key, groups[key], gold, images, keys[donors[i]]):
            public.append(job)
            labels.append(label)
        if split == "dev":
            match_dev(i, public, labels, old_public, old_labels)
    require(len(public) == len(labels) == PER_GROUP * len(keys), "Incomplete plan")
    plan.mkdir()
    dump(plan/"split.json", summary)
    for table, rows in (("public", public), ("labels", labels)):
        file = table + ".jsonl"
        old.write_rows(plan/file, rows)
        names = [file] if table == "public" else [file, "split.json"]
        dump(plan/(table+".seal.json"), dict(n=len(rows), code=digest(Path(__file__)),
             train=old.TRAIN, seed=old.SEED, split=split, files={f: digest(plan/f) for f in names}))
    print(split, len(keys), "groups", len(set(ids)), "clusters", len(images), "images", len(public), "contexts")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("mq13", type=Path)
    parser.add_argument("plan", type=Path)
    parser.add_argument("--split", required=True, choices=("dev", "hold"))
    args = parser.parse_args()
    prepare(args.data, args.mq13, args.plan, args.split)
