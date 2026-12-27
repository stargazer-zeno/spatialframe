"""Stream the pinned train questions and join the MQ97 scene projection.

python -BI scripts/mq98_read.py MQ97_RUN NEW_DIR [READY_SHA256]
If reading ahead, transfer only compressed bytes until the protocol and
extractor have been sealed. No image, test split or raw question is saved.
"""
import hashlib
import json
from pathlib import Path
import sys
import time

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
import mq97_blind
from mq97_input import digest, require
from mq97_prefetch import compressed, read
import mq97_trace

ROOT = Path(__file__).resolve().parents[1]/"reports"
SHA = "78161e1d6f280d7d736e368d12d52157bcacc3b96fa0952d6357a7cb29e761b3"


def upstream(base):
    support = mq97_blind.verify(base/"blind")
    counts = mq97_trace.verify(base/"blind", base/"trace")
    replay = json.loads((ROOT/"mq97_roles/replay.json").read_bytes())
    require(counts == replay["counts"] and support["questions"] == replay["sources"]["questions"] and
            support["questions"]["deflate"] == SHA, "train release")
    return support


def barrier(path):
    end = time.monotonic()+1800
    while not path.is_file():
        require(time.monotonic() < end, "protocol not ready")
        time.sleep(3)
    files = {}
    for line in path.read_text().splitlines():
        sha, name = line.split()
        files[name] = sha
    require(set(files) == {"reports/mq98_policy/protocol.md", "scripts/mq98_read.py",
                           "scripts/mq98_extract.py"}, "barrier")
    require(all(digest(ROOT.parent/name) == sha for name, sha in files.items()), "changed protocol")


def main(base, out, ready=None):
    require(not out.exists(), "existing output")
    support = upstream(base)
    data = compressed("questions")
    require(hashlib.sha256(b"".join(data)).hexdigest() == SHA, "changed questions")
    print("pinned compressed bytes", sum(map(len, data)), flush=True)
    if ready:
        barrier(ready)
    from mq98_extract import extract
    meta = {}
    extract(base, out, read("questions", data, meta), meta, support)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
