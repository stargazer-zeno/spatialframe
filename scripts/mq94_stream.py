"""Stream the pinned GQA train members for mq94_project, checking ranges and CRC.

This library takes a member index and a destination for verification metadata.
It yields JSON records from memory and never writes raw source members to disk.
"""
import codecs
import hashlib
import json
import re
import struct
import time
import urllib.request
import zlib

BASE = "https://downloads.cs.stanford.edu/nlp/data/gqa/"
# Offsets and checksums read from the ZIP central directories, in split order.
MEMBERS = (
    (1109518910, 108362786, 1236128669, 3639198460),
    (889448721, 108987277, 1235712327, 3358791422),
    (120797316, 109582709, 1235890885, 2780208069),
    (230380129, 110164318, 1235521715, 999773261),
    (451005067, 111167663, 1235772941, 1790298422),
    (671341353, 108521385, 1235477906, 4173235892),
    (562172834, 109168415, 1235068698, 1423593230),
    (779862842, 109585775, 1235539281, 4246167528),
    (340544551, 110460412, 1236032518, 3599521035),
    (998436102, 111082704, 1235981804, 2867566321),
    (256, 39244729, 317399800, 1125499751),
)
ARCHIVES = (("questions1.2.zip", 1498616372, '"5c9a1875-59531234"'),
            ("sceneGraphs.zip", 44824862, '"5c567f5e-2abf91e"'))
KEY = re.compile(r'\s*([,{])\s*"([A-Za-z0-9_-]+)"\s*:\s*')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for b in iter(lambda: stream.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def fetch(file, start, size):
    """Retry from the next unread byte, with the exact ETag on each request."""
    name, total, etag = ARCHIVES[file]
    stop = start+size
    require(0 <= start < stop <= total, "range")
    for attempt in range(4):
        try:
            req = urllib.request.Request(BASE+name, headers={
                "Range": f"bytes={start}-{stop-1}", "If-Match": etag, "Accept-Encoding": "identity"})
            with urllib.request.urlopen(req, timeout=45) as r:
                require(r.status == 206 and r.geturl() == req.full_url and
                        r.headers["Content-Range"] == f"bytes {start}-{stop-1}/{total}" and
                        r.headers["ETag"] == etag, "source version or range")
                while start < stop:
                    b = r.read(min(1 << 17, stop-start))
                    if not b:
                        raise OSError("short range")
                    start += len(b)
                    yield b
            return
        except (OSError, ConnectionError) as e:
            if attempt == 3 or start >= stop:
                raise
            print("retry", name, start, type(e).__name__, flush=True)
            time.sleep(2**attempt)


def inflate(blocks, size, crc, meta):
    z = zlib.decompressobj(-15)
    h, raw = hashlib.sha256(), hashlib.sha256()
    count = length = check = 0
    for b in blocks:
        h.update(b)
        count += len(b)
        part = z.decompress(b)
        length += len(part)
        require(length <= size and not z.unused_data, "invalid deflate length")
        check = zlib.crc32(part, check)
        raw.update(part)
        yield part
    require(z.eof and check == crc and length == size, "train member integrity")
    meta.update(bytes=count, raw_bytes=length, crc32=check, deflate=h.hexdigest(), raw=raw.hexdigest())


def member(i, meta):
    require(type(i) is int and 0 <= i <= 10, "train only")
    file = int(i == 10)
    name = "train_sceneGraphs.json" if file else f"train_all_questions/train_all_questions_{i}.json"
    offset, length, size, crc = MEMBERS[i]
    header = b"".join(fetch(file, offset, 30+len(name)))
    require(header[:4] == b"PK\x03\x04" and header[30:] == name.encode("ascii"), "member")
    flags, method, actual, n, m, k, extra = struct.unpack_from("<HH4xLLLHH", header, 6)
    require((flags, method, actual, n, m, k) == (0, 8, crc, length, size, len(name)), "header")
    meta.update(archive=ARCHIVES[file][0], member=name, offset=offset, etag=ARCHIVES[file][2])
    begin = offset+len(header)+extra
    require(begin+length <= min([a for a, *_ in MEMBERS[:10] if a > offset]+[1217881800])
            if not file else begin+length < ARCHIVES[1][1], "bounds")
    # Request within-member ranges so short-lived proxies need not buffer a full ZIP.
    blocks = (chunk for start in range(begin, begin+length, 16 << 20)
              for chunk in fetch(file, start, min(16 << 20, begin+length-start)))
    yield from inflate(blocks, size, crc, meta)
    require(meta["bytes"] == length, "compressed length")


def records(blocks):
    """Decode a JSON map in bounded blocks, including split UTF-8 and split keys."""
    decode = codecs.getincrementaldecoder("utf8")()
    read = json.JSONDecoder().raw_decode
    buf, first = "", True
    for block in blocks:
        buf += decode.decode(block)
        pos = 0
        while True:
            k = KEY.match(buf, pos)
            if not k:
                break
            require(k[1] == ("{" if first else ","), "root delimiter")
            try:
                item, end = read(buf, k.end())
            except json.JSONDecodeError:
                break
            require(isinstance(item, dict), "non-object")
            yield k[2], item
            pos, first = end, False
        buf = buf[pos:]
        require(len(buf) < 1 << 24, "unexpected member layout")
    require(not first and (buf+decode.decode(b"", final=True)).strip() == "}", "truncated JSON")
