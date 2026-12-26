"""Compare panel and MirrorQA decoded RGB hashes, without reading answers.

python -B scripts/mq57_pixels.py BLIND NEW.json
Checks all available dedup images against pinned file hashes. Does not detect near duplicates.
"""
import argparse
from collections import Counter
from hashlib import sha256
import io
from pathlib import Path
from PIL import Image

from mq16_fit import require
from mq8_data import IMAGES, dump
from mq57_panel import mirror
from mq57_prepare import views, photo


def fingerprint(im):
    return im.size, sha256(im.convert("RGB").tobytes()).hexdigest()


def run(blind, out):
    panel = {fingerprint(photo(r)) for r in views(blind)}
    sizes = {key[0] for key in panel}
    other = mirror()
    c = Counter(dict(checked=0, missing=0, same_size=0, pixel_matches=0))
    seen = set()
    for r in other:
        name = r["image"]
        require(Path(name).name == name, "image basename")
        p = IMAGES/"images"/name
        if not p.is_file():
            c["missing"] += 1
            continue
        data = p.read_bytes()
        require(sha256(data).hexdigest() == r["sha256"], "local image changed")
        c["checked"] += 1
        seen.add(r["sha256"])
        with Image.open(io.BytesIO(data)) as im:
            if im.size in sizes:
                c["same_size"] += 1
                c["pixel_matches"] += int(fingerprint(im) in panel)
    c["missing_unique_hashes"] = len({r["sha256"] for r in other}-seen)
    print(c)
    dump(out, c)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("blind", type=Path)
    cli.add_argument("out", type=Path)
    run(**vars(cli.parse_args()))
