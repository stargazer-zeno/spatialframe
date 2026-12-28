"""Static SAM 2.1 box-prompt experiment on a single idle GPU.

python -B scripts/mq106_capture.py PROMPTS PIN RGB_ROOT PRIOR_ROOT MODEL NEW
Reads only the image and its single box. Outputs packed masks plus a receipt.
"""
import argparse
import os
from pathlib import Path
import time

import numpy as np
from PIL import Image

from mq8_data import digest, dump
from mq76_capture import load_static, PINS
from mq77_inputs import load
from mq77_policy import require
from mq106_inputs import stamp, SEED


def prompts(folder, pin):
    meta = load(folder/"seal.json", pin)
    require(all(meta[k] == v for k, v in stamp().items()), "design drift")
    p = load(folder/"prompts.json", meta["files"]["prompts.json"])
    require(len(p) == len({r["sha"] for r in p}) and
            all(set(r) == {"file", "sha", "box"} for r in p), "prompt schema")
    return meta["kind"], p


def photo(r, root, prior):
    name = Path(r["file"])
    require(not name.is_absolute() and ".." not in name.parts, "unsafe image name")
    path = prior/name if (prior/name).is_file() else root/name
    require(not path.is_symlink() and digest(path) == r["sha"], "image mismatch")
    with Image.open(path) as im:
        require(im.format == "JPEG", "JPEG expected")
        return im.convert("RGB")


def unpack(path, records):
    data = path.read_bytes()
    images, offset = [], 0
    for v in records:
        h, w = v["grid"]
        size = (h*w+7)//8
        view = np.frombuffer(data, np.uint8, count=size, offset=offset)
        mask = np.unpackbits(view, count=h*w).reshape(h, w)
        require(int(mask.sum()) == v["area"], "mask count")
        offset += size
        images.append(mask)
    require(offset == len(data), "extra masks")
    return images


def main(folder, pin, rgb, prior, model, out):
    import torch
    import transformers
    import PIL
    kind, table = prompts(folder, pin)
    require(torch.cuda.device_count() == 1 and torch.cuda.mem_get_info()[0] >= 16*1024**3,
            "expected one idle GPU")
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    torch.cuda.set_per_process_memory_fraction(.12, 0)
    out.mkdir()
    print(kind, len(table), os.getpid(), torch.cuda.get_device_name(0), flush=True)
    start = time.monotonic()
    processor, net = load_static(model)
    torch.cuda.synchronize()
    ready = time.monotonic()

    @torch.inference_mode()
    def infer(im, rect):
        w, h = im.size
        x, y, a, b = rect
        require(0 <= x < a <= w and 0 <= y < b <= h, "box bounds")
        batch = processor(images=im, input_boxes=[[rect]], return_tensors="pt")
        scaled = batch["input_boxes"]
        require(tuple(scaled.shape) == (1, 1, 4) and
                np.allclose(scaled.numpy()[0, 0], np.array(rect)*([1024/w, 1024/h]*2),
                            atol=.001), "box scaling")
        result = net(pixel_values=batch["pixel_values"].cuda(), input_boxes=scaled.cuda(),
                     multimask_output=False)
        grid = (270, 480) if kind == "visor" else (h, w)
        pred = result.pred_masks
        require(tuple(pred.shape[:3]) == (1, 1, 1) and pred.ndim == 5 and
                result.iou_scores.shape == (1, 1, 1) and torch.isfinite(pred).all().item(),
                "invalid output")
        quality = result.iou_scores.item()
        require(np.isfinite(quality), "quality")
        arr = torch.nn.functional.interpolate(pred[0].float(), grid, mode="bilinear", align_corners=False)
        return (arr[0, 0] > 0).cpu().numpy(), quality

    records = []
    with (out/"masks.bin").open("xb") as f:
        for i, row in enumerate(table):
            im = photo(row, rgb, prior)
            if kind == "visor":
                require(im.size == (1920, 1080), "VISOR original size")
            t = time.monotonic()
            mask, quality = infer(im, row["box"])
            elapsed = time.monotonic()-t
            if not i:
                repeat, q = infer(im, row["box"])
                require(np.array_equal(mask, repeat) and abs(q-quality) < 1e-5, "unstable first image")
                print("repeat matched", im.size, mask.shape, flush=True)
            f.write(np.packbits(mask).tobytes())
            records.append(dict(sha=row["sha"], size=im.size, grid=mask.shape, quality=quality,
                                area=int(mask.sum()), elapsed=round(elapsed, 6)))
            if (i+1) % 100 == 0:
                print(i+1, "images", round(time.monotonic()-ready, 2), "s", flush=True)
    stats = dict(images=len(table), repeat=1, empty=sum(v["area"] == 0 for v in records),
                 torch=torch.__version__, cuda=torch.version.cuda, numpy=np.__version__,
                 transformers=transformers.__version__, pillow=PIL.__version__,
                 device=torch.cuda.get_device_name(0), peak_mib=round(torch.cuda.max_memory_allocated()/2**20, 1),
                 init_s=round(ready-start, 2), with_io_s=round(time.monotonic()-ready, 2),
                 median_ms=round(1000*float(np.median([r["elapsed"] for r in records])), 2))
    dump(out/"records.json", records)
    dump(out/"seal.json", dict(files={n: digest(out/n) for n in ("records.json", "masks.bin")},
         inputs=pin, model=PINS, seed=SEED, code=digest(Path(__file__)), stats=stats))
    print(out.resolve(), digest(out/"seal.json"), stats, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("pin")
    cli.add_argument("paths", type=Path, nargs=4)
    args = cli.parse_args()
    main(args.folder, args.pin, *args.paths)
