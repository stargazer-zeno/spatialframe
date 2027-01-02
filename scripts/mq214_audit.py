"""Independently decode original inputs and exhaustively recount MirrorQA pairs.

python -B scripts/mq214_audit.py ASSETS MQ139 FULL_INPUTS COVERAGE_JSON NEW_JSON
No image content, paths or per-question identifiers are written to the report.
"""
import csv
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
from itertools import combinations
import json
from math import comb
from pathlib import Path
import sys

from PIL import Image

ROOT = Path("data/annotations/native_official_v3")
ROSTER = "1dda06dfc6468c62f315dc6685f8d770d76282094e7c258a810790b64cf43af3"
PUBLIC = "98b23cc569d134d252b559f9f3bc5250496141314752bfd56fa2689fd2e86291"
MANIFEST = "aa67d14527e207ea4630366141d2db1b5984c5d1cc4ebaad44bc86b5d9184acf"
HISTORY = "3209a1b834ef4d3ba8ef7108a55375ecef6da379fb43655f08a6be0828ef4ec0"
LEGACY = "bdf9a6abb6c9bf078afaa3607b6d29324bac0e0090abfb54bf61d6c582e661df"


def check(ok, message):
    if not ok:
        raise ValueError(message)


def pinned(path, expected):
    blob = path.read_bytes()
    check(sha256(blob).hexdigest()==expected, "file mismatch: "+path.name)
    return blob


def pixels(blob):
    with Image.open(BytesIO(blob)) as image:
        rgb = image.convert("RGB")
        h = sha256()
        for size in rgb.size:
            h.update(size.to_bytes(4, "big"))
        h.update(rgb.tobytes())
        return h.hexdigest(), list(rgb.size)


def source(assets, bank, inputs):
    native = json.loads(pinned(ROOT/"manifest.json", MANIFEST))["outputs"]["test_inputs.jsonl"]
    a = pinned(ROOT/"test_inputs.jsonl", native).splitlines()
    b = pinned(assets/"public_inputs/MirrorQA_test.jsonl", PUBLIC).splitlines()
    frozen = json.loads(pinned(inputs/"seal.json", ROSTER))["files"]["rows.json"]
    rows = json.loads(pinned(inputs/"rows.json", frozen))
    check(len(rows)==len(a)==len(b)==1107, "population")
    images = json.loads(pinned(bank/"data/seal.json", HISTORY))["files"]["images.jsonl"]
    inventory = {i["sha"]:i["pixel"] for i in
                 map(json.loads, pinned(bank/"data/images.jsonl", images).splitlines())}
    legacy = pinned(Path("data/mirrorqa_dedup_v1/dedup_decisions.csv"), LEGACY)
    index = {v["image"]:v for v in csv.DictReader(legacy.decode().splitlines())
             if v["legacy_split"]=="test"}
    check(len(index)==1107, "official roster")
    seen = set()
    for row, line, public in zip(rows, a, b, strict=True):
        r, p = json.loads(line), json.loads(public)
        check(set(r)=={"id","image","question","options"}, "native schema")
        check(set(p)==set("id benchmark subset image image_sha256 extra_images question options source_group".split()),
              "public schema")
        key = Path(r["image"]).name
        check(key in index and key not in seen, "image identifier")
        seen.add(key)
        check(r["id"]==row["key"]==sha256(key.encode()).hexdigest()[:20] and
              p["id"]==row["uid"]==sha256(("MirrorQA|test|"+r["id"]).encode()).hexdigest(),
              "identity")
        check(row["family"]==index[key]["family"] and row["sha"]==index[key]["sha256"]==p["image_sha256"]
              and row["image"]==p["image"] and row["options"]==r["options"]==p["options"]
              and row["question"]==r["question"]==p["question"], "input alignment")
        row.update(source=p["source_group"], legacy=index[key]["source_group"], **row["groups"])

    def decode(row):
        pixel, size = pixels(pinned(assets/row["image"], row["sha"]))
        check(size==row["size"] and pixel==inventory[row["sha"]], "pixel binding")
        row["pixel"] = pixel

    with ThreadPoolExecutor(max_workers=2) as pool:
        for i, _ in enumerate(pool.map(decode,rows),1):
            if i%200==0:
                print("decoded", i, flush=True)
    return rows


def exhaustive(rows, key):
    # Reconstruct components from unordered matching pairs, without group counts.
    covered, components = set(), set()
    differences = {field:set() for field in ("pixel","question","part")}
    pairs = 0
    for i,j in combinations(range(len(rows)),2):
        a,b = rows[i],rows[j]
        if a[key]!=b[key]:
            continue
        covered.update((i,j))
        components.add(a[key])
        pairs += 1
        for field, keys in differences.items():
            if a[field]!=b[field]:
                keys.add(a[key])
    return dict(unique=len(rows)-len(covered)+len(components), multi=len(components),
                covered=len(covered), pairs=pairs, distinct_pixels=len(differences["pixel"]),
                distinct_prompts=len(differences["question"]), distinct_routes=len(differences["part"]))


def verify(rows, report):
    people = [r for r in rows if r["family"]=="human2"]
    check(len(rows)==report["total"] and len(people)==report["humans"] and
          Counter(r["family"] for r in rows)==report["families"] and
          Counter(r["part"] or "unrouted" for r in people)==report["routes"], "population counts")
    check(len(rows)-len(people)==report["excluded_nonhuman"], "nonhuman")
    check(len({r["uid"] for r in rows})==len(rows), "duplicate query")
    keys = ("sha","pixel","legacy","source","primary","near","wording","combined","question")
    check({k:exhaustive(people,k) for k in keys}==report["human_groups"], "human pair totals")
    check({k:exhaustive(rows,k) for k in keys[:2]}==report["all_images"], "image totals")
    matches = Counter("+".join(sorted((a["family"],b["family"]))) for a,b in combinations(rows,2)
                      if a["pixel"]==b["pixel"])
    check(matches["human2+human2"]==report["same_person_pair_upper_bound"]==0,
          "identity review required")
    check(report["eligible_groups"]==report["eligible_questions"]==0 and
          report["excluded_human_singleton"]==len(people) and
          report["status"]=="no_human_image_pairs" and report["outcomes_read"] is False and
          report["full_minus_m"] is None, "empty comparison must be unavailable")
    return dict(decoded=len(rows), files=len({r["sha"] for r in rows}),
                rgb_images=len({r["pixel"] for r in rows}), pairs=comb(len(rows),2),
                human_pairs=comb(len(people),2), same_rgb_by_family=dict(matches),
                human_group_keys=len(keys), mismatches=0)


if __name__=="__main__":
    assets, bank, inputs, coverage, output = map(Path, sys.argv[1:])
    result = verify(source(assets,bank,inputs),json.loads(coverage.read_bytes()))
    print(result)
    with output.open("x") as f:
        print(json.dumps(result,indent=2,sort_keys=True),file=f)
