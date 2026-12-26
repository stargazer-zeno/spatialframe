"""Build the MQ63 blind request list from MQ16, MQ8, MQ37 and pinned MQ61 data.

python -B scripts/mq63_views.py BASE MQ8 MQ37_RUN MQ61_INPUT NEW
No target labels. Geometry and poses are never exposed in text.
"""
import argparse
from pathlib import Path
import re
import numpy as np
from mq8_data import digest, dump, pair
from mq8_vlm import tag
from mq16_fit import require, load
from mq23_transfer import verify
from mq30_data import plan
from mq33_inputs import image
from mq34_views import specifications
from mq39_inputs import rows
from mq57_capture import SUFFIX
from mq61_score import array
from mq62_views import SOURCE

PROTOCOL = Path(__file__).resolve().parents[1]/"reports/mq63_reflect/protocol.md"
FLAG = re.compile(r"\d|#|left|right|clockwise|east|west|o.clock|portside|starboard|"
                  r"\b(text|letter|sign|logo|word|number|digit|written|writing|name|read|clock)\w*\b", re.I)


def render(im, pts, flip):
    from PIL.Image import Transpose
    a, b = [tag(im, pts, s) for s in (0, 1)]
    if not flip:
        return [a, b]
    return [a, b, b.transpose(Transpose.FLIP_LEFT_RIGHT), a.transpose(Transpose.FLIP_LEFT_RIGHT)]


def build(base, archive, prior, folder):
    verify(folder, {"seal.json": SOURCE})
    verify(folder, load(folder/"seal.json")["files"])
    test = array(folder/"target.npz")
    public = plan(base)[0]
    jobs = []
    for j, (i, im, joints, _) in enumerate(rows(base, archive, prior, "full")):
        q = public[i]
        require(i == test["ids"][j] and im["name"] == q["name"] and im["sha"] == q["sha"], "order")
        pts, left = pair(joints, *im["size"])
        require(bool(pts) == bool(test["state"][j] == 3), "coverage")
        if not pts:
            continue
        w, h = im["size"]
        require(1-2*left == test["h"][j] and all(0 <= w-1-x < w and 0 <= y < h for x, y in pts),
                "geometry")
        text = q["question"]+SUFFIX
        specs, slots = specifications(q, "hand", dict(original=pts))
        require(slots["original"] == 0 and [r[1:] for r in specs[2:]] ==
                [(text, pts, 0), (text, pts, 1)], "prior specification")
        flip = FLAG.search(q["question"]) is None
        views = render(image(im), pts, flip)
        if flip:
            for k in range(2):
                np.testing.assert_array_equal(np.asarray(views[k])[:, ::-1], np.asarray(views[3-k]))
        jobs.append(dict(**im, text=text, points=pts, reflect=flip))
    require(len(jobs) == 184 and len({j["sha"] for j in jobs}) == 184, "selection")
    return jobs


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("base", "archive", "prior", "folder", "out"):
        cli.add_argument(k, type=Path)
    args = vars(cli.parse_args())
    out = args.pop("out")
    rows_out = build(**args)
    out.mkdir()
    dump(out/"jobs.json", rows_out)
    info = dict(n=len(rows_out), reflect=sum(t["reflect"] for t in rows_out),
                odd=sum(int(t["sha"][-1], 16) % 2 for t in rows_out if t["reflect"]),
                jobs=digest(out/"jobs.json"), code=digest(Path(__file__)), protocol=digest(PROTOCOL))
    dump(out/"selection.json", info)
    print(info)
