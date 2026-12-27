"""Bounded HTTPS read-ahead for mq97_trace, using memory only.

python -BI scripts/mq97_prefetch.py BLIND OUT [BLIND_EXIT_FILE]
Optional exit file allows transfer to overlap blind CPU/network work.
Do not decompress either member or join data until blind seal validation.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import struct
import sys
import time

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from mq97_input import URL, ETAG, PINS, TOTAL, fetch, inflate, items, require, ROOT, PLAN, digest
from mq97_blind import verify


def compressed(kind):
    pos, size, length, crc = PINS[kind]
    name = f"CLEVR_v1.0/{kind}/CLEVR_train_{kind}.json"
    head = b"".join(fetch(pos, 30+len(name)))
    require(head[:4] == b"PK\x03\x04" and head[30:] == name.encode(), "train header")
    flags, method, c, n, m, k, pad = struct.unpack_from("<HH4xLLLHH", head, 6)
    require((flags, method, c, n, m, k) == (0, 8, crc, size, length, len(name)), "header fields")
    start = pos+len(head)+pad
    require(start+size <= TOTAL, "member bounds")
    block = 2 << 20

    def get(i):
        return b"".join(fetch(i, min(block, start+size-i)))

    data = []
    with ThreadPoolExecutor(max_workers=3) as executor:
        for i, chunk in enumerate(executor.map(get, range(start, start+size, block))):
            data.append(chunk)
            print(time.strftime("%H:%M:%S", time.gmtime()), kind, i, len(chunk), flush=True)
    require(sum(map(len, data)) == size, "incomplete member")
    return data


def read(kind, blocks, meta):
    pos, size, length, crc = PINS[kind]
    meta.update(url=URL, etag=ETAG, offset=pos, member=f"CLEVR_v1.0/{kind}/CLEVR_train_{kind}.json")
    pieces = (b[i:i+131072] for b in blocks for i in range(0, len(b), 131072))
    yield from items(inflate(pieces, length, crc, meta), kind)
    require(meta["bytes"] == size, "length")


def run(blind, out, ready=None):
    require(PLAN == digest(ROOT/"protocol.md") and not out.exists(), "plan")
    if ready is None:
        verify(blind)
    data = {k: compressed(k) for k in PINS}
    if ready is not None:
        stop = time.monotonic()+3600
        while not ready.is_file():
            require(time.monotonic() < stop, "blind stage not complete")
            time.sleep(4)
        require(ready.read_text().strip() == "0", "blind stage failed")
    support = verify(blind)
    from mq97_trace import trace
    trace(blind, out, support, lambda k, m: read(k, data[k], m))


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
