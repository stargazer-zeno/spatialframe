"""Fetch only the MQ57 training panel from the public revision, verifying LFS.

python -B scripts/mq57_fetch.py PANEL PRIVATE_IMAGE_DIR
Recheck existing files. Never replace existing data. No credentials required.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import re
import time
import urllib.request
from mq8_data import digest
from mq16_fit import load, require
from mq57_panel import REPO, REV
import mq57_panel


def read_panel(panel):
    seal = load(panel/"seal.json")
    require(digest(panel/"rows.json") == seal["rows"] and
            digest(Path(mq57_panel.__file__)) == seal["code"], "panel version")
    rows = load(panel/"rows.json")
    require(len(rows) == 112 and sum(r["bytes"] for r in rows) == 20172233, "unexpected panel")
    return rows


def fetch(r, root):
    path = r["path"]
    require(re.fullmatch(r"part[0-9]{2}/HICO_train2015_[0-9]{8}\.jpg", path), "training names")
    dst = root/Path(path).name
    url = f"https://huggingface.co/datasets/{REPO}/resolve/{REV}/{path}"
    if not dst.exists():
        for attempt in range(3):
            try:
                with urllib.request.urlopen(url, timeout=20) as response:
                    data = response.read(r["bytes"]+1)
                require(len(data) == r["bytes"] and sha256(data).hexdigest() == r["sha"], "LFS")
                with dst.open("xb") as f:
                    f.write(data)
                break
            except (OSError, TimeoutError) as e:
                print(path, attempt, type(e).__name__, getattr(e, "code", None), flush=True)
                if attempt < 2:
                    time.sleep(2**attempt)
    return dst.is_file() and digest(dst) == r["sha"]


def run(panel, root):
    rows = read_panel(panel)
    root.mkdir(exist_ok=True)
    require(fetch(rows[0], root), "first image unavailable")
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda row: fetch(row, root), rows))
    print("checked", sum(results), "of", len(rows))
    require(all(results), "missing or invalid photos")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("panel", type=Path)
    cli.add_argument("root", type=Path)
    run(**vars(cli.parse_args()))
