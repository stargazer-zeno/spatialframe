"""Read only the two official CLEVR v1.0 train members for MQ97.

Called by mq97_blind and mq97_trace. Verify ranges, lengths, ETag, CRC,
array boundaries and source digests. Write no archive or raw questions.
"""
import codecs
import hashlib
import json
from pathlib import Path
import re
import struct
import time
import urllib.request

from mq94_stream import require, inflate, digest
from mq94_support import write

URL = "https://dl.fbaipublicfiles.com/clevr/CLEVR_v1.0_no_images.zip"
ETAG = '"3fdac7d8fb7aff710dd69a98a06dd739-6"'
TOTAL = 89363837
PINS = {"scenes": (6245541, 29227327, 158989265, 1033905500),
        "questions": (47335674, 42019406, 712815105, 1390312630)}
PLAN = "e300e49e0f0fa5cc40acec9eff9aa43cefd62c9c3019d9802a87582fbd78d9a0"
ROOT = Path(__file__).resolve().parents[1]/"reports/mq97_roles"


def held(im):
    h = hashlib.sha256(("mq97/"+str(im)).encode()).digest()
    return int.from_bytes(h[:8], "big") % 10 >= 7


def hashed(s):
    return hashlib.sha256(" ".join(re.findall("[a-z0-9]+", s.lower())).encode()).hexdigest()[:32]


def fetch(start, length):
    stop = start+length
    require(0 <= start < stop <= TOTAL, "archive bounds")
    for attempt in range(4):
        try:
            req = urllib.request.Request(URL, headers={"Range": f"bytes={start}-{stop-1}",
                                         "If-Match": ETAG, "Accept-Encoding": "identity"})
            with urllib.request.urlopen(req, timeout=45) as r:
                require(r.status == 206 and r.geturl() == URL and r.headers["ETag"] == ETAG and
                        r.headers["Content-Range"] == f"bytes {start}-{stop-1}/{TOTAL}", "range")
                while start < stop:
                    x = r.read(min(1 << 17, stop-start))
                    if not x:
                        raise OSError("short range")
                    start += len(x)
                    yield x
            return
        except OSError as e:
            if attempt == 3 or start >= stop:
                raise
            print("retry", attempt+1, start, type(e).__name__, flush=True)
            time.sleep(2**attempt)


def member(kind, meta):
    pos, size, length, crc = PINS[kind]
    name = f"CLEVR_v1.0/{kind}/CLEVR_train_{kind}.json"
    head = b"".join(fetch(pos, 30+len(name)))
    require(head[:4] == b"PK\x03\x04" and head[30:] == name.encode(), "train only")
    flags, method, c, n, m, k, pad = struct.unpack_from("<HH4xLLLHH", head, 6)
    require((flags, method, c, n, m, k) == (0, 8, crc, size, length, len(name)), "header")
    start = pos+len(head)+pad
    require(start+size <= TOTAL, "offset")
    meta.update(url=URL, etag=ETAG, offset=pos, member=name)
    blocks = (b for i in range(start, start+size, 8 << 20)
              for b in fetch(i, min(8 << 20, start+size-i)))
    yield from inflate(blocks, length, crc, meta)


def items(blocks, kind):
    decoder = codecs.getincrementaldecoder("utf8")()
    read = json.JSONDecoder().raw_decode
    buf = prefix = ""
    opened = ended = False
    first = True
    for b in blocks:
        buf += decoder.decode(b)
        if not opened:
            match = re.search('"'+kind+r'"\s*:\s*\[', buf)
            if not match:
                require(len(buf) < 16384, "array header")
                continue
            prefix, buf = buf[:match.end()], buf[match.end():]
            opened = True
        pos = 0
        while not ended:
            saved = pos
            while pos < len(buf) and buf[pos].isspace():
                pos += 1
            if pos == len(buf):
                break
            if buf[pos] == "]":
                ended = True
                break
            if not first:
                require(buf[pos] == ",", "object delimiter")
                pos += 1
                while pos < len(buf) and buf[pos].isspace():
                    pos += 1
            try:
                item, pos = read(buf, pos)
            except json.JSONDecodeError:
                pos = saved
                break
            require(isinstance(item, dict) and item["split"] == "train", "non-train record")
            first = False
            yield item
        buf = buf[pos:]
        require(len(buf) <= 1 << 20, "object size")
    require(ended and not first, "missing terminator")
    tail = json.loads(prefix+buf+decoder.decode(b"", final=True))
    require(tail[kind] == [] and tail["info"]["split"] == "train", "split")


def records(kind, meta):
    yield from items(member(kind, meta), kind)


def program(q):
    ops = []
    for i, node in enumerate(q["program"]):
        args = node["inputs"]
        require(all(isinstance(n, int) and 0 <= n < i for n in args), "noncausal edge")
        values = node["value_inputs"]
        require(len(values) <= 1, "arity")
        ops.append((node["function"], args, values[0] if values else None))
    return ops


def steps(ops):
    """All local spatial resolutions and the terminal one, if present."""
    direct, final = [], None
    for j, (op, args, _) in enumerate(ops):
        if op != "unique":
            continue
        i = args[0]
        while ops[i][0].startswith("filter_"):
            i = ops[i][1][0]
        if ops[i][0] == "relate":
            direct.append((i, j))
            if ops[-1][0].startswith("query_") and ops[-1][1] == [j]:
                final = j
    return direct, final


def record(q, ops):
    direct, final = steps(ops)
    return [q["image_index"], q["question_index"], hashed(q["question"]),
            int(any(op == "relate" for op, _, _ in ops)), len(direct), int(final is not None)]
