"""Fetch pinned GigaHands poses and indexed MP4/timing ranges for mq9.

Use python scripts/mq9_fetch.py DATA [--clips RUN/plan.json] in a private cache.
Anonymous HTTPS only. No extraction of archive paths. Noncommercial research only.
See reports/mirrorqa_views for citation and license.
"""
import argparse
import csv
import gzip
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time
import urllib.request as http

REV = "0908ac4be5688d8c5c881807348e872c3e67cba9"
ROOT = "https://huggingface.co/datasets/freddie007/GigaHands/resolve/" + REV + "/"
SESSIONS = "p039-noodle-1 p008-cleaning p047-laptop-1 p040-tool p041-plant-2 p013-tablet p007-stone p002-firstaid".split()
INDEX = "1c59526e2de7c6c8c7c0c465178fb9289c1a197cea551d5ecd33d1fa2db03e77"


def get(path, key, size, start=None, sha=None):
    if not path.exists():
        for trial in range(3):
            try:
                headers = {} if start is None else {"Range": f"bytes={start}-{start+size-1}"}
                with http.urlopen(http.Request(ROOT+key, headers=headers), timeout=55) as r:
                    if start is not None:
                        prefix = f"bytes {start}-{start+size-1}/"
                        if r.status != 206 or not r.headers.get("Content-Range","").startswith(prefix):
                            raise IOError("unexpected range")
                    elif r.status != 200:
                        raise IOError("expected whole object")
                    raw = r.read(size+1)
                    if len(raw) != size:
                        raise IOError("size mismatch")
                break
            except (OSError, ValueError) as e:
                print(path.name, trial, type(e).__name__, getattr(e,"code",""), flush=True)
                if trial == 2:
                    raise IOError(path.name) from None
                time.sleep(2+trial)
        if sha and hashlib.sha256(raw).hexdigest() != sha:
            raise ValueError(path.name)
        with path.open("xb") as f:
            f.write(raw)
    h = hashlib.sha256(path.read_bytes()).hexdigest()
    if path.stat().st_size != size or (sha and sha != h):
        raise ValueError(path.name)
    print(path.name, size, h, flush=True)


def fetch(data, plan, times=False):
    data.mkdir(exist_ok=True, parents=True)
    get(data/"index.csv.gz", "multiview_rgb_vids/tar_index.csv.gz", 14631361, sha=INDEX)
    tasks = []
    if not plan:
        for s, size in zip(SESSIONS, (4630239,5696582,5932098,6070470,10078265,
                                       21381471,22185433,22720471)):
            name = s+".tar.gz"
            tasks.append((data/name, "hand_poses/"+name, size))
    else:
        need = {(p["session"],p["seq"],cam) for p in json.loads(plan.read_bytes())
                for cam in p["cams"]}
        files = {}
        with gzip.open(data/"index.csv.gz", "rt") as f:
            for r in csv.DictReader(f):
                if r["session"] not in SESSIONS:
                    continue
                k = (r["session"],int(r["sequence"]),r["camera"])
                if k in need:
                    assert r['tar']=="multiview_rgb_vids/"+k[0]+".tar"
                    files.setdefault(k, {})[Path(r['file']).suffix] = r
        assert set(files)==need
        for (s,n,c), parts in sorted(files.items()):
            assert set(parts)=={'.mp4','.txt'} and c.startswith('brics-odroid-') and '/' not in c
            for ext,row in parts.items():
                if times and ext!=".txt":
                    continue
                tasks.append((data/f"{s}_{n:03}_{c}{ext}",row["tar"],int(row["size"]),int(row["offset"])))
        print("selected bytes",sum(t[2] for t in tasks),flush=True)
        assert sum(t[2] for t in tasks) <= 240_000_000
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda x: get(*x), tasks))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("--clips",type=Path)
    p.add_argument("--timing-only",action="store_true")
    a = p.parse_args()
    fetch(a.data,a.clips,a.timing_only)
