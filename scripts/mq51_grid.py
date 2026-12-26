"""Freeze MQ48 anonymous positions and verify actual input grids without labels.

python -B scripts/mq51_grid.py BASE ARCHIVE FIRST SECOND PRIOR LOWER_RESPONSE
    LOWER_CAPTURE HAND_RESPONSE HAND_CAPTURE METER MODELS NEW
Outputs private per-image geometry and checksums. No model forward or scoring.
"""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from mq8_data import digest, dump
from mq16_fit import load, require
from mq23_transfer import verify
from mq30_data import plan
from mq33_inputs import image
from mq34_vlm import processor, settings
from mq43_decide import hands, lower_jobs
from mq49_cross import PINS, inputs

METER = "83d78df13033165baf49c3e3a859897dc200d534b68fa3c37fef914d91007687"
BUDGET = {"low": (65536, 65536), "default": (65536, 524288), "high": (524288, 524288)}


def points(requests, slots, scene):
    """Take only the ordered anonymous pair that was actually rendered."""
    slot = slots[scene]
    if slot is None:
        return []
    views = [v for v in requests if v[0] in (f"act{slot}_0", f"act{slot}_1")]
    require([v[3] for v in views] == [0, 1] and views[0][2] == views[1][2], "position mismatch")
    xy = views[0][2]
    require(np.shape(xy) == (2, 2) and xy[0][0] < xy[1][0], "anonymous order")
    return xy


def population(base, archive, first, second, prior, lower_response, lower_capture,
               hand_response, hand_capture):
    public, idx, _, parts = plan(base)
    rows = {}
    for kind, scene, response, capture in [
            ("lower", "frame", lower_response, lower_capture),
            ("hand", "original", hand_response, hand_capture)]:
        folder = response/"blind"
        require(digest(folder/"seal.json") == PINS[kind], "wrong run")
        actual, (ids, obs) = inputs(folder, base, archive, public, idx,
            [capture, response/"q4", response/"q8"], [first, second] if kind == "lower" else None,
            prior if kind == "hand" else None)
        jobs = (lower_jobs(first, second, capture, public, idx) if kind == "lower" else
                hands(base, archive, prior, capture))[1]
        require(actual == kind and [j[0] for j in jobs] == ids.tolist(), "input order")
        for n, (i, im, requests, slots) in enumerate(jobs):
            xy = points(requests, slots, scene)
            require(i not in rows and all(bool(xy) == bool(obs[k][scene][2][n])
                                          for k in ("q4", "q8")), "coverage")
            if xy:
                a = np.asarray(xy)
                require((a >= 0).all() and (a < im["size"]).all(), "outside image")
            rows[int(i)] = (kind, str(parts[i]), im, xy)
    require(Counter(r[1] for r in rows.values()) == {"hand": 240, "foot": 245, "leg": 124}
            and sum(bool(r[3]) for r in rows.values()) == 435, "cohort")
    return rows


def dimensions(size):
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize
    w, h = size
    result = {}
    for key, (low, high) in BUDGET.items():
        height, width = smart_resize(h, w, 32, low, high)
        require(height % 32 == width % 32 == 0 and min(height, width) > 0, "resize")
        result[key] = [height//32, width//32]
    return result


def layout(p, rows, cols):
    """Encode each 16px patch in two RGB channels, check the full flattened sequence."""
    from PIL import Image
    codes = np.arange(4*rows*cols).reshape(2*rows, 2*cols)
    rgb = np.stack([codes % 256, codes//256, 255-codes % 256], -1).astype(np.uint8)
    ref = rgb.reshape(rows, 2, cols, 2, 3).transpose(0, 2, 1, 3, 4).reshape(-1, 3)
    batch = p(images=Image.fromarray(rgb.repeat(16, 0).repeat(16, 1)),
              do_resize=False, return_tensors="pt")
    patches = batch["pixel_values"].numpy().reshape(-1, 3, 2, 16, 16)
    require(batch["image_grid_thw"].tolist() == [[1, rows*2, cols*2]] and
            np.max(np.abs((patches+1)*127.5-ref[:, :, None, None, None])) < .01, "patch order")


def run(base, archive, first, second, prior, lower_response, lower_capture, hand_response,
        hand_capture, meter, models, out):
    import torch
    torch.set_num_threads(1)
    out.mkdir()
    require(digest(meter/"files.json") == METER, "unknown MQ47 inputs")
    verify(meter, load(meter/"files.json"))
    items = population(base, archive, first, second, prior, lower_response, lower_capture,
                       hand_response, hand_capture)
    print("verified captures", len(items), flush=True)
    common = None
    for key in ("q4", "q8"):
        p = processor(models, settings(archive, key)).image_processor
        require((p.patch_size, p.merge_size, p.temporal_patch_size) == (16, 2, 2), "patch sizes")
        history = load(meter/(key+".json"))
        rows = []
        for kind in ("lower", "hand"):
            require(sum(r["pilot"] for r in history[kind]) == 20, "pilot count")
            for r in history[kind]:
                i = r["i"]
                src, part, im, xy = items[i]
                sizes = dimensions(im["size"])
                h, w = sizes["default"]
                batch = p(images=image(im), return_tensors="pt")
                require(src == kind and h*w == r["visual"] and
                        batch["image_grid_thw"].tolist() == [[1, 2*h, 2*w]] and
                        tuple(batch["pixel_values"].shape) == (4*h*w, 1536), "grid mismatch")
                if r["pilot"]:
                    layout(p, h, w)
                rows.append(dict(i=i, size=im["size"], xy=xy, grids=sizes, part=part,
                                 pilot=r["pilot"], sha=im["sha"]))
                if len(rows) % 100 == 0:
                    print(key, len(rows), flush=True)
        require(len(rows) == len({r["i"] for r in rows}) == len(items), "meter ids")
        require(common is None or common == rows, "processor disagreement")
        common = rows
    dump(out/"grid.json", common)
    dump(out/"seal.json", dict(meter=METER, capture=PINS, processors=["q4", "q8"],
         source=digest(Path(__file__)), files={"grid.json": digest(out/"grid.json")}))
    print("grid verified", len(common), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("base archive first second prior lower_response lower_capture hand_response "
                "hand_capture meter models out").split():
        parser.add_argument(arg, type=Path)
    run(**vars(parser.parse_args()))
