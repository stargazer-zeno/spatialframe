"""Pinned train metadata and hashed question features for MQ96.

Used by mq96_blind and mq96_targets. The official distribution mixes splits.
Only the training records enter the audit. No original file is written to disk.
"""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
import subprocess
import time
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[1]/"reports/mq96_sets"
PLAN = "acd70fd3c4f3eeff154fb6be02dbe15737415c4d8f1d4569b0ff298b3b8304b4"
REV = "81eede59b3ac070049f597d023c0ff08d1fb80e9"
REFS = "grefs(unc).json"
INST = "instances.json"
PINS = {REFS: (58950386, "cc37c5ff95373c78a6a3f98b4c7bc67fde387ea8514752a1392db64223eb3366"),
        INST: (120213916, "7f86adb7f4c39db19c7f02a3cc604d17f8016e4c4e8312652d0acc4eae3a2cbd")}
LEX = set(("left right leftmost rightmost top bottom upper lower above below under over front behind "
           "back between middle center centre nearest closest farthest furthest beside").split())
AXES = {word: axis for axis, terms in (("l", "left leftmost"), ("r", "right rightmost"),
        ("t", "top above upper over"), ("b", "bottom lower below under")) for word in terms.split()}
NUM = dict(zip("zero one two three four five six seven eight nine".split(), "0123456789"))
NUM.update({k: k for k in list("0123456789")+["both", "all", "none", "no"]})


def require(value, why):
    if not value:
        raise ValueError(why)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def key(s):
    return hashlib.sha256(s.encode()).hexdigest()[:32]


def held(im):
    return int(key("mq96/"+str(im))[:16], 16) % 10 >= 7


def write(path, obj):
    with path.open("x") as stream:
        print(json.dumps(obj, sort_keys=True, indent=2, allow_nan=False), file=stream)


def fetch(name):
    size, sha = PINS[name]
    url = "https://huggingface.co/datasets/FudanCVL/gRefCOCO/resolve/"+REV+"/"+quote(name)
    for attempt in range(3):
        res = subprocess.run(["curl", "-q", "-fsSL", "--proto", "=https", "--proto-redir", "=https",
                              "--connect-timeout", "18", "--max-time", "155", "--max-filesize", str(size),
                              url], capture_output=True)
        if res.returncode == 0:
            require(len(res.stdout) == size and hashlib.sha256(res.stdout).hexdigest() == sha, "source")
            print("verified", name, size, sha, flush=True)
            return json.loads(res.stdout)
        print("transport", name, "attempt", attempt+1, "curl code", res.returncode, flush=True)
        if attempt < 2:
            time.sleep(2**attempt)
    raise RuntimeError("HTTPS transfer failed")


def features(text):
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    s = " ".join(tokens)
    axis = next((AXES[t] for t in tokens if t in AXES), "")
    number = next((NUM[t] for t in tokens if t in NUM), "-")
    lr = int(bool(set(tokens) & {"left", "right", "leftmost", "rightmost"}))
    spatial = int(bool(set(tokens) & LEX) or " next to " in " "+s+" ")
    n = len(tokens)
    length = int(n > 3)+int(n > 6)+int(n > 10)
    return [key(s), [key(t) for t in tokens], spatial, lr, axis, str(length)+"/"+number+"/"+str(lr)]


def blind_rows(records):
    seen, other = set(), set()
    rows = defaultdict(list)
    for r in records:
        if r["split"] != "train":
            other.add(int(r["image_id"]))
            continue
        im, ref = int(r["image_id"]), int(r["ref_id"])
        require(r["sentences"], "empty reference")
        for s in r["sentences"]:
            sid = int(s["sent_id"])
            ident = (im, ref, sid)
            require(ident not in seen, "duplicate question identity")
            seen.add(ident)
            rows[im].append([ref, sid, *features(s["sent"])])
    require(not (rows.keys() & other), "train image overlap with official held-out")
    require(rows, "no train rows")
    return rows
