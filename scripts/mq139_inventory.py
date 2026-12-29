"""Audit answer-free MirrorQA assets and write private positional links and fingerprints.

python -B scripts/mq139_inventory.py ASSETS NEW
The CLI reads only *_inputs, public_inputs, manifests, the legacy CSV and images.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
import json
from pathlib import Path
import struct

from PIL import Image, ImageOps
from mq8_data import digest, dump
from mq74_photos import dhash
from mq77_policy import require

BASE = Path("data/annotations")
CSV = Path("data/mirrorqa_dedup_v1/dedup_decisions.csv")
PLAN = Path("reports/mq139_native/protocol.md")
DEC = "bdf9a6abb6c9bf078afaa3607b6d29324bac0e0090abfb54bf61d6c582e661df"
PINS = dict(train="5892242881f0694a35dd5941fbfca39fe558dd546eb996572c63ed4dcc523a7f",
            dev="7330bc7070e11f66b8b9c40a94c69848600cf82f8249a13d5c98b4b3ef170198",
            test="98b23cc569d134d252b559f9f3bc5250496141314752bfd56fa2689fd2e86291")
MANIFEST = dict(native_final_review_v2="3192446966a4197c4a6c041ddacd3f07de87e52e6315f1ef4084f9ea68f58d9a",
                native_official_v3="aa67d14527e207ea4630366141d2db1b5984c5d1cc4ebaad44bc86b5d9184acf")
COUNTS = dict(train=2247, dev=556, test=1107)
PUBLIC = set("id benchmark subset image image_sha256 extra_images question options source_group".split())


def pinned(path, expected):
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == expected, "input digest "+path.name)
    return raw


def opaque(s):
    return sha256(s.encode()).hexdigest()


def legacy():
    rows = list(csv.DictReader(pinned(CSV, DEC).decode().splitlines()))
    index = {x["image"]: x for x in rows}
    require(len(index) == len(rows) == 5549 and Counter(x["legacy_split"] for x in rows) ==
            dict(train=3880, val=562, test=1107), "official population")
    return index


def check_pair(split, public, native, meta):
    require(set(public) == PUBLIC and set(native) == {"id","image","question","options"}, "schema")
    name = Path(native["image"]).name
    key = native["id"]
    h = public["image_sha256"]
    require(meta["image"] == name and meta["legacy_split"] == ("val" if split == "dev" else split)
            and key == opaque(name)[:20] and public["id"] == opaque(f"MirrorQA|{split}|{key}"),
            "identity or split")
    require(public["benchmark"] == "MirrorQA" and public["subset"] == split and not public["extra_images"]
            and h == meta["sha256"] and public["image"] in (f"images/{h[:2]}/{h}.jpeg", f"images/{h[:2]}/{h}.png"),
            "image source")
    options = public["options"]
    require(native["options"] == options and native["question"] == public["question"] and
            all(v.startswith(chr(65+j)+".") and v[2:].strip() for j,v in enumerate(options))
            and meta["family"] in ("human2", "animal2", "animal4")
            and len(options) == int(meta["family"][-1]), "question, options or family")
    return dict(key=key, uid=public["id"], sha=h, family=meta["family"], source=public["source_group"],
                legacy=meta["source_group"], question=public["question"], options=options)


def inputs(assets):
    index = legacy()
    linked, files = {}, {}
    for split, n in COUNTS.items():
        d = "native_final_review_v2" if split == "train" else "native_official_v3"
        outputs = json.loads(pinned(BASE/d/"manifest.json", MANIFEST[d]))["outputs"]
        f = ("val" if split == "dev" else split)+"_inputs.jsonl"
        native = pinned(BASE/d/f, outputs[f]).splitlines()
        public = pinned(assets/"public_inputs"/f"MirrorQA_{split}.jsonl", PINS[split]).splitlines()
        require(len(native) == len(public) == n, "length")
        rows = []
        for p,t in zip(public,native,strict=True):
            a,b = json.loads(p),json.loads(t)
            meta = index[Path(b["image"]).name]
            rows.append(check_pair(split,a,b,meta))
            require(files.setdefault(a["image_sha256"],a["image"]) == a["image"], "path drift")
        linked[split] = rows
    for k in ("uid","key"):
        require(len({r[k] for rows in linked.values() for r in rows}) == sum(COUNTS.values()), "duplicate id")
    return linked, files


def basic(im):
    # Same bit order and default Pillow resampling as scripts/near_candidates.py.
    p = list(im.convert("L").resize((9,8)).getdata())
    v = 0
    for i in range(72):
        if i % 9 < 8:
            v = (v << 1) | int(p[i] > p[i+1])
    return v


def fingerprint(path, expected):
    from io import BytesIO
    with Image.open(BytesIO(pinned(path,expected))) as image:
        rgb = image.convert("RGB")
        key = sha256(struct.pack(">II", *rgb.size)+rgb.tobytes()).hexdigest()
        return dict(size=list(rgb.size), pixel=key, bits=dhash(rgb), basic=basic(rgb),
                    mirror=basic(ImageOps.mirror(rgb)))


def main(assets, out):
    rows, files = inputs(assets)
    out.mkdir()
    dump(out/"links.json", rows)
    print("native and public rows verified", {s:len(v) for s,v in rows.items()},len(files),flush=True)
    def read_image(pair):
        h, rel = pair
        return h, fingerprint(assets/rel,h)
    with ThreadPoolExecutor(max_workers=2) as pool, (out/"images.jsonl").open("x") as f:
        for j,(h,fp) in enumerate(pool.map(read_image,files.items()),1):
            print(json.dumps(dict(sha=h,**fp)),file=f)
            if j%500 == 0:
                f.flush()
                print("decoded",j,flush=True)
    dump(out/"seal.json",dict(code=digest(Path(__file__)),plan=digest(PLAN),public=PINS,native=MANIFEST,
         legacy=DEC,files={k:digest(out/k) for k in ("links.json","images.jsonl")}))
    print("decoded",j,"verified",digest(out/"seal.json"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("assets",type=Path)
    cli.add_argument("out",type=Path)
    main(**vars(cli.parse_args()))
