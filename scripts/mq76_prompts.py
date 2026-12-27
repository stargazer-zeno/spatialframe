"""Build separate box-only prompts and scoring joins for the MQ76 pilot.

python -B scripts/mq76_prompts.py RAW_TRAIN_CACHE MQ22_TRAIN NEW_DIR
Input is the existing MQ12 subset. No downloads. Do not publish row files.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from mq8_data import digest, dump
from mq75_data import SOURCE, label, raster, require

TRAIN = "db6fbfd3b1240c53d9e68d39a079bd9391e3912db832cff4159f955cbffd0b24"


def prompt_path(raw, record):
    root = (raw / "rgb_frames/train").resolve()
    path = root / record["file"]
    require(set(record) == {"file", "sha256", "boxes"} and not path.is_symlink()
            and path.resolve().is_relative_to(root) and digest(path) == record["sha256"], "image")
    boxes = np.array(record["boxes"])
    require(boxes.shape == (3, 4) and np.isfinite(boxes).all() and np.all(boxes >= 0) and
            np.all(boxes[:, 2:] <= [1920, 1080]) and np.all(boxes[:, :2] < boxes[:, 2:]),
            "box coordinates")
    return path


def prompts(folder):
    seal = json.loads((folder / "inputs.json").read_bytes())
    require(seal["source"] == TRAIN and seal["code"] == digest(Path(__file__)) and
            seal["queries"] == digest(folder / "queries.json"), "input seal")
    rows = json.loads((folder / "queries.json").read_bytes())
    require(len(rows) == 42 and len({r["sha256"] for r in rows}) == 27, "input coverage")
    return rows


def prepare(raw, source, out):
    from PIL import Image
    from mq8_contacts import box
    from mq8_visor import center
    from mq12_visor import select
    from mq22_contact import verify
    from mq75_contact import rectangle
    require(digest(source / "seal.json") == SOURCE, "MQ22 revision")
    kept = [r for r in verify(source)[0] if r.get("targets")]
    lookup = {(r["video"], r["image"]): (i, r) for i, r in enumerate(kept)}
    src = sha256()
    queries, joins, masks, boxes = [], [], [], []
    root = raw / "rgb_frames/train"
    for path in sorted((raw / "annotations/train").glob("*.json")):
        buf = path.read_bytes()
        src.update(sha256(buf).digest())
        for frame in json.loads(buf)["video_annotations"]:
            im = frame["image"]
            require(im["video"] == path.stem and Path(im["name"]).name == im["name"], "frame")
            file = Path(path.stem.split("_")[0]) / path.stem / im["name"]
            image = root / file
            if not image.is_file():
                continue
            sha = digest(image)
            src.update(bytes.fromhex(sha))
            with Image.open(image) as pic:
                require(pic.format == "JPEG" and pic.size == (1920, 1080), "unexpected RGB")
                pic.load()
            i, old = lookup[path.stem, im["name"]]
            _, hands, targets, _ = select(frame)
            hands.sort(key=lambda h: center(box(h)))
            objects = sorted([obj for _, obj in targets], key=lambda o: o["name"].strip().casefold())
            require(len(objects) == len(old["targets"]) and
                    [center(box(h)) for h in hands] == old["hands"], "candidate mismatch")
            for t, obj in enumerate(objects):
                ref = old["targets"][t]
                require(obj["name"].strip().casefold() == ref["name"] and
                        center(box(obj)) == ref["point"], "target linkage")
                items = hands + [obj]
                queries.append(dict(file=file.as_posix(), sha256=sha, boxes=list(map(box, items))))
                joins.append((i, t, label(hands, obj)))
                masks.append(list(map(raster, items)))
                boxes.append(list(map(rectangle, items)))
    require(src.hexdigest() == TRAIN, "MQ12 training inventory")
    require(len(queries) == 42 and len(set(r["file"] for r in queries)) == 27
            and len({i for i, _, _ in joins}) == 27 and sum(j for _, j, _ in joins) == 15,
            "subset")
    out.mkdir()
    dump(out / "queries.json", queries)
    dump(out / "inputs.json", dict(code=digest(Path(__file__)), source=TRAIN,
                                    queries=digest(out / "queries.json")))
    np.savez_compressed(out / "reference.npz", row=np.array(joins),
                        human=np.array(masks, dtype=bool), box=np.array(boxes, dtype=bool))
    dump(out / "reference.json", dict(reference=digest(out / "reference.npz"), source=SOURCE,
                                       inputs=digest(out / "inputs.json")))
    print("Training prompts", len(prompts(out)), "images", len({r["sha256"] for r in queries}),
          "input SHA", digest(out / "inputs.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("raw", "source", "out"):
        parser.add_argument(name, type=Path)
    prepare(**vars(parser.parse_args()))
