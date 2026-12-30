"""MQ160 label-free selection and image rotations.

python -B scripts/mq160_plan.py TRAIN16 FULL_INPUTS NEW_PLAN
Only existing MirrorQA training inputs and a frozen branch indicator are used.
"""
import argparse
from collections import defaultdict
from hashlib import sha256
import io
from pathlib import Path
import re
import numpy as np

from mq8_data import checked, digest, dump, IMAGES
from mq16_fit import load, require
from mq16_features import view
from mq158_fit import FIT, ORDER
from mq158_score import PINS

LEXICON = {
    "position": "leftmost rightmost middle frontmost top below",
    "vertical": "up upward down downward raised raising suspended air ground",
    "relative": "forward backward front behind side direction",
}


def flags(question):
    words = set(re.findall("[a-z]+", question.lower()))
    return [k for k, terms in LEXICON.items() if words.intersection(terms.split())]


def donor_index(rows, tags):
    buckets = defaultdict(list)
    for i, (r, t) in enumerate(zip(rows, tags, strict=True)):
        buckets[t["fold"], r["question"], tuple(r["options"])].append(i)
    result = [-1]*len(rows)
    for ids in buckets.values():
        if len(ids) < 2:
            continue
        for i, j in zip(ids, ids[1:]+ids[:1]):
            require(rows[i]["sha"] != rows[j]["sha"] and tags[i]["group"] != tags[j]["group"],
                    "donor identity")
            result[i] = j
    return result


def picture(row):
    from PIL import Image
    name = row["name"]
    require(name == Path(name).name, "image name")
    b = (IMAGES/"images"/name).read_bytes()
    require(sha256(b).hexdigest() == row["sha"], "source image")
    with Image.open(io.BytesIO(b)) as im:
        return im.convert("RGB")


def transform(im, turn, mode):
    from PIL import Image
    require(mode in ORDER, "unknown transform")
    return view(im.transpose(Image.Transpose.ROTATE_90) if turn else im, mode)


def select(root, full):
    require(digest(root/"fit/seal.json") == FIT, "training inventory")
    d = root/"plan"
    require(digest(d/"seal.json") == load(root/"fit/seal.json")["inputs"], "MQ16 plan")
    for k, v in PINS.items():
        require(digest(full/k) == v, "branch record")
    data = checked(d, "public.jsonl", "seal.json")
    idx = checked(d, "index.jsonl", "seal.json")
    active = np.array([x["kind"] == "original" for x in load(full/"routes.json")])
    with np.load(full/"mirror.npz") as z:
        ids = z["ids"][active]
        require(len(ids) == 223 and np.all(np.diff(ids) > 0) and min(ids) >= 0
                and max(ids) < len(data) == len(idx) == 1072, "selection")
        rows = [data[i] for i in ids]
        tags = [idx[i] for i in ids]
        np.testing.assert_array_equal([r["sha"] for r in rows], z["sha"][active])
        np.testing.assert_array_equal([r["part"] for r in tags], z["part"][active])
    require(all(set(r) == {"name", "sha", "question", "options"} for r in rows), "row fields")
    return dict(ids=ids.tolist(), folds=[t["fold"] for t in tags],
                flags=[flags(r["question"]) for r in rows], donor=donor_index(rows, tags),
                order=list(ORDER), rows=rows, source=FIT, code=digest(Path(__file__)))


def prepare(root, full, out):
    obj = select(root, full)
    for r in obj["rows"]:
        image = picture(r)
        require(image.width > 0 and image.height > 0, "image dimensions")
    print(len(obj["ids"]), "images verified", sum(map(bool, obj["flags"])), "direction flags",
          sum(i >= 0 for i in obj["donor"]), "donors", flush=True)
    dump(out, obj)
    print("plan", digest(out))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "full", "out"):
        p.add_argument(k, type=Path)
    prepare(**vars(p.parse_args()))
