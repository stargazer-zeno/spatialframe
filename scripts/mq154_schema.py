"""Read 32 KiB at the pinned converted ENIGMA-51 train.json local header.

python -B scripts/mq154_schema.py NEW_JSON
Uses curl with TLS verification. Saves header metadata only, not the payload.
"""
import argparse
from hashlib import sha256
from pathlib import Path
import struct
import subprocess
import zlib

from mq8_data import dump
from mq153_catalog import URL, SIZE, ETAG, FOLDER, check, first

MEMBER = FOLDER + "train.json"
OFFSET = 65644023
LENGTH = 32768
PREFIX = "b42c75a5bf30c7bf25e25400710f6cb82e95c3235c416b4a47af0f11eda3d113"
HEADER = "b579f26e267b81e60acf949108f0fc0103105b331163c5fd02d743213a7e45aa"


def head_fields(text):
    result = {}
    for key in ("categories", "images", "annotations"):
        try:
            rows = first(text, key, key != "categories")
            result[key] = [row["name"] for row in rows] if key == "categories" else sorted(rows)
        except (KeyError, TypeError, ValueError):
            result[key] = None
    return result


def decode(response):
    initial = response[-LENGTH:]
    headers = response[:-LENGTH].decode("ascii").splitlines()
    check(any(h.startswith("HTTP/") and h.split()[1:2] == ["206"] for h in headers), "status")
    fields = {s.split(":", 1)[0].lower(): s.split(":", 1)[1].strip() for s in headers if ":" in s}
    check(fields.get("etag") == ETAG and fields.get("content-range")
          == f"bytes {OFFSET}-{OFFSET+LENGTH-1}/{SIZE}", "version or range")
    check(sha256(initial[:30]).hexdigest() == HEADER and sha256(initial).hexdigest() == PREFIX,
          "training prefix")
    n, x = struct.unpack("<HH", initial[26:30])
    check(x < 8192 and initial[30:30+n] == MEMBER.encode(), "entry")
    text = zlib.decompressobj(-15).decompress(initial[30+n+x:], 1024*1024).decode("utf-8", "replace")
    return dict(prefix_bytes=len(initial), member=MEMBER, sha256=PREFIX, etag=ETAG, fields=head_fields(text))


def run(path):
    check(not path.exists(), "output exists")
    cmd = ["curl", "--silent", "--show-error", "--fail", "--max-time", "60", "--connect-timeout",
           "18", "--proto", "=https", "--max-filesize", str(LENGTH), "-H", "Accept-Encoding: identity",
           "--range", f"{OFFSET}-{OFFSET+LENGTH-1}", "-H", f"If-Range: {ETAG}", "-D", "-", URL]
    result = decode(subprocess.run(cmd, stdout=subprocess.PIPE, check=True).stdout)
    dump(path, result)
    print(result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    run(cli.parse_args().output)
