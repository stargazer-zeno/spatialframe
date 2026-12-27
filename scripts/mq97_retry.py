"""Verified range reader for the MQ97 SpatialSense supplement.

python -BI scripts/mq97_retry.py OUTPUT.json
Use the same Zenodo record and checksum as mq97_sense. Never persist partial
bytes or accept an unchecked record. Resume within a range after timeouts.
"""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sys
import time
import urllib.request

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from mq97_sense import ROOT, SS, EXT, URL, audit, write, require, digest

SIZE = 5954904
BLOCK = 512 * 1024


def part(start):
    end = min(start+BLOCK, SIZE)
    buf = bytearray()
    for trial in range(5):
        try:
            cur = start+len(buf)
            req = urllib.request.Request(URL+"?download=1", headers={
                "Range": f"bytes={cur}-{end-1}", "Accept-Encoding": "identity"})
            with urllib.request.urlopen(req, timeout=90) as r:
                require(r.status == 206 and r.headers["Content-Range"] ==
                        f"bytes {cur}-{end-1}/{SIZE}", "wrong range")
                while start+len(buf) < end:
                    b = r.read1(min(65536, end-start-len(buf)))
                    if not b:
                        raise OSError("incomplete range")
                    buf.extend(b)
            print("range", start, end, "complete", flush=True)
            return bytes(buf)
        except OSError as e:
            if trial == 4:
                raise
            print("retry", start, len(buf), type(e).__name__, flush=True)
            time.sleep(2**trial)


def run(out):
    require(digest(ROOT/"extension.md") == EXT and not out.exists(), "preflight")
    with ThreadPoolExecutor(max_workers=3) as executor:
        raw = b"".join(executor.map(part, range(0, SIZE, BLOCK)))
    require(len(raw) == SIZE and hashlib.sha256(raw).hexdigest() == SS, "digest")
    print("verified", len(raw), SS, flush=True)
    records = json.loads(raw)
    print("training keys", Counter(tuple(sorted(x.keys())) for x in records if x["split"] == "train"))
    result = audit(records)
    write(out, dict(source=URL, sha256=SS, protocol=EXT, counts=result))
    for fold, counts in result.items():
        print(fold, counts)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
