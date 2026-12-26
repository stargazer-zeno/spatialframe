"""Check or fetch the frozen 242 public training images, then check decoded overlap."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path

from mq8_data import digest, dump
from mq16_fit import load, require
from mq57_fetch import fetch, read_panel
from mq57_prepare import photo, PANEL

ROWS = "a9d45118adfff2b40d48abc2ed3d5fa2da2bf8b86a213abc6ae7f0f37b230d9e"


def run(panel, old, root, out):
    require(digest(panel/"rows.json") == ROWS and digest(old/"rows.json") == PANEL, "selection")
    rows = load(panel/"rows.json")
    require(root.is_dir() and len(rows) == 242, "paths or rows")
    with ThreadPoolExecutor(max_workers=4) as pool:
        ok = []
        for flag in pool.map(lambda r: fetch(r, root), rows):
            ok.append(flag)
            if len(ok) % 25 == 0 or len(ok) == len(rows):
                print("verified", sum(ok), "of", len(ok), flush=True)
    require(all(ok), "missing or invalid photos")
    seen, views = set(), []
    for r in read_panel(old) + rows:
        image = str(root/Path(r["path"]).name)
        item = dict(image=image, **{k: r[k] for k in ("sha", "name", "person", "size")})
        im = photo(item)
        key = (im.size, sha256(im.tobytes()).hexdigest())
        require(key not in seen, "pixel overlap")
        seen.add(key)
        if len(seen) > 112:
            views.append(item)
    require(len(views) == len(rows), "old panel")
    out.mkdir()
    dump(out/"views.json", views)
    dump(out/"seal.json", dict(panel=ROWS, views=digest(out/"views.json"),
                               distinct=len(seen), code=digest(Path(__file__))))
    print("unique RGB images", len(seen))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("panel", "old", "root", "out"):
        cli.add_argument(key, type=Path)
    run(**vars(cli.parse_args()))
