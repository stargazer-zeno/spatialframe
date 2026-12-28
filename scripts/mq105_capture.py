"""MQ105 paired InternVL crop and localization probe, one GPU, no answers.

python -B scripts/mq105_capture.py INPUTS SEAL_SHA IVL_MODEL_DIR NEW
Saves the raw two-colour logits, costs and provenance for mq105_score.
"""
import argparse
from importlib.metadata import version
import math
from pathlib import Path
import time

from mq8_data import digest, dump
from mq33_inputs import image
from mq34_views import render, specifications
from mq77_inputs import load, seal
from mq77_policy import require
from mq91_backend import local_model, tokenizer, forward, SEED, REVISION
from mq91_views import texts
from mq105_prepare import versions


def region(size, xy):
    """A single crop enclosing both original candidates. No recentering a particular side."""
    w, h = size
    x, y = zip(*xy)
    pad = max(.22 * min(size), math.dist(*xy) * .5)
    return (max(0, math.floor(min(x)-pad)), max(0, math.floor(min(y)-pad)),
            min(w, math.ceil(max(x)+pad)), min(h, math.ceil(max(y)+pad)))


def tile(im):
    from PIL import Image, ImageOps
    return ImageOps.pad(im, (448, 448), method=Image.Resampling.BICUBIC, color=(128, 128, 128))


def views(r):
    native = not r["h"]
    require(not native or r["recovered"], "no pair")
    xy, h = (r["alt_xy"], r["alt_h"]) if native else (r["xy"], r["h"])
    im = image(r["photo"])
    bounds = region(im.size, xy)
    # Keep the image/prompt renderer blind to route, previous predictions and filenames.
    prompt = dict(question=r["question"], options=r["options"])
    specs, _ = specifications(prompt, r["part"], {"pair": xy})
    marked, jobs = [], []
    for code, text, points, swap in specs[2:]:
        explicit = texts(text, r["part"], h, r["photo"]["sha"], swap)["E"]
        spec = (code, explicit, points, swap)
        marked.append(render(im, spec))
        jobs.append(("E", swap, spec))
    if native:
        return marked, jobs, ("restore",)
    return ([tile(x) for x in marked] + [tile(x.crop(bounds)) for x in marked],
            jobs + [("Z", j+2, spec) for _, j, spec in jobs], ("full", "zoom"))


def main(folder, pin, root, out):
    import torch
    info = seal(folder, pin)
    require(info["version"] == versions(), "stale route")
    rows = [r for r in load(folder/"rows.json") if r["h"] or r["recovered"]]
    require(len(rows) == 477, "probe population")
    out.mkdir()
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    start = time.monotonic()
    tok = tokenizer(root)
    model = local_model(root)
    torch.cuda.synchronize()
    loaded = time.monotonic()
    print("Loaded", REVISION, round(loaded-start, 2), flush=True)
    # Test direct native forward equivalence on both rendering paths in all three parts.
    pilots = [next(r for r in rows if r["part"] == p and bool(r["h"]) == b)
              for b in (True, False) for p in ("hand", "foot", "leg")]
    pilot_ids = {r["i"] for r in pilots}
    order = pilots + [r for r in rows if r["i"] not in pilot_ids]
    result, tile_count, count = [], 0, 0
    with torch.inference_mode():
        for j, r in enumerate(order):
            frames, jobs, arms = views(r)
            response = forward(model, tok, frames, jobs, check=j < len(pilots))
            if r["h"]:
                require(response["tiles"] == 1 and response["tokens"][:2] == response["tokens"][2:],
                        "single tile budget")
            result.append(dict(i=r["i"], arms=arms, **response))
            tile_count += response["tiles"] * len(frames)
            count += len(response["tokens"])
            if j+1 == len(pilots):
                dump(out/"pilot.json", result)
                print("Native checks", [v["drift"] for v in result], flush=True)
            if (j+1) % 50 == 0:
                print(j+1, "cases", count, "views", round(time.monotonic()-loaded, 1), "s", flush=True)
    torch.cuda.synchronize()
    elapsed = time.monotonic()
    stats = dict(rows=len(result), inputs=count, tiles=tile_count, device=torch.cuda.get_device_name(0),
                 peak_mib=round(torch.cuda.max_memory_allocated()/2**20, 1), cuda=torch.version.cuda,
                 load_s=round(loaded-start, 2), probe_s=round(elapsed-loaded, 2),
                 versions={k: version(k) for k in ("numpy", "pillow", "torch", "transformers")})
    dump(out/"logits.json", result)
    dump(out/"seal.json", dict(files={k: digest(out/k) for k in ("pilot.json", "logits.json")},
                               code=digest(Path(__file__)), inputs=pin, model=REVISION,
                               seed=SEED, stats=stats))
    print(out.resolve(), digest(out/"seal.json"), stats, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("pin")
    cli.add_argument("models", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    main(args.folder, args.pin, args.models, args.out)
