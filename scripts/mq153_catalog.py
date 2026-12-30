"""Inspect the training metadata of the ENIGMA-51 release linked by HOI-Synth.

python -B scripts/mq153_catalog.py NEW_JSON
Reads just the ZIP directory and one training header in memory over strict HTTPS.
See reports/mq153_native/README.md for scope. No validation, test or image payloads.
"""
import argparse
from hashlib import sha256
import io
import json
from pathlib import Path
import re
import struct
from urllib.request import HTTPRedirectHandler, Request, build_opener
from zipfile import ZipFile
import zlib

URL = "https://iplab.dmi.unict.it/sharing/hoi-synth/annotations_enigma_51.zip"
SIZE = 114224395
ETAG = '"66953ffc-6ceed0b"'
DIR = 114222990
HASH = "8a428e1c6a2a4297c263c2db2be6e0881d4907508fe0540dc1389c7fd272731e"
FOLDER = "datasets/enigma-51/annotations/"
FILE = FOLDER+"train_25.json"


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args):
        raise ValueError("unexpected redirect")


def fetch(start, stop):
    check(0 <= start < stop <= SIZE and stop-start <= 32768, "range budget")
    req = Request(URL, headers={"Range": f"bytes={start}-{stop-1}", "If-Range": ETAG,
                                "Accept-Encoding": "identity"})
    with build_opener(NoRedirect()).open(req, timeout=45) as res:
        check(res.status == 206 and res.headers["Content-Range"] == f"bytes {start}-{stop-1}/{SIZE}"
              and res.headers["ETag"] == ETAG, "range or version mismatch")
        data = res.read(stop-start+1)
        check(len(data) == stop-start, "length")
        return data


def directory():
    raw = fetch(DIR, SIZE-22)
    check(sha256(raw).hexdigest() == HASH, "unexpected directory")
    tail = struct.pack("<4s4H2IH", b"PK\x05\x06", 0, 0, 12, 12, len(raw), 0, 0)
    with ZipFile(io.BytesIO(raw+tail)) as archive:
        entries = [v for v in archive.infolist()
                   if re.fullmatch(FOLDER+r"train(?:_10|_25|_50)?\.json", v.filename)]
    check(len(set(v.filename for v in entries)) == len(entries) == 4, "training lists")
    return {v.filename: v for v in entries}


def prefix(data):
    check(len(data) == 32768 and data[:4] == b"PK\x03\x04", "header")
    n, extra = struct.unpack("<HH", data[26:30])
    check(data[30:30+n] == FILE.encode("ascii") and extra < 8192, "training member")
    body = zlib.decompressobj(-15).decompress(data[30+n+extra:], 1024*1024)
    return body.decode("utf-8", errors="strict")


def first(text, key, in_list=False):
    marker = r'"'+key+r'"\s*:\s*'+(r'\[\s*' if in_list else '')
    m = re.search(marker, text)
    check(m is not None, "field unavailable in prefix: "+key)
    return json.JSONDecoder().raw_decode(text, m.end())[0]


def inspect(text):
    cats = first(text, "categories")
    check(isinstance(cats, list) and all(isinstance(c.get("name"), str) for c in cats), "classes")
    return dict(categories=[c["name"] for c in cats], first_image_fields=sorted(first(text, "images", True)),
                first_annotation_fields=sorted(first(text, "annotations", True)))


def summary():
    entries = directory()
    z = entries[FILE]
    check(z.header_offset == 49182534 and z.compress_type == 8 and not z.flag_bits & 1, "train_25")
    data = fetch(z.header_offset, z.header_offset+32768)
    return dict(source=URL, archive_bytes=SIZE, directory_sha256=HASH,
                training_files={name.split("/")[-1]: [v.compress_size, v.file_size] for name, v in entries.items()},
                member="train_25.json", prefix_bytes=len(data), prefix_sha256=sha256(data).hexdigest(),
                schema=inspect(prefix(data)), complete_population=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    a = parser.parse_args()
    result = summary()
    print(result)
    with a.out.open("x") as f:
        print(json.dumps(result, indent=2, sort_keys=True), file=f)
