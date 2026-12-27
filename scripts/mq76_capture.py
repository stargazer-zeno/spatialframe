"""Offline, single-GPU static SAM capture for previously exposed training frames.

python -B scripts/mq76_capture.py RAW_CACHE PROMPTS MODEL NEW_DIR
Only the input receipt and prompt list are read from PROMPTS. Writes private masks.
"""
import argparse
import os
from pathlib import Path
import sys
import time

import numpy as np

from mq8_data import digest, dump
from mq75_data import SEED, require
import mq76_geometry as geometry
from mq76_prompts import prompts, prompt_path

PINS = {
    "config.json": "860aff9751b139d83a4ad7df1e5535416fded533e0ead02625edbefcb9953cce",
    "model.safetensors": "48c14467e5cf9e51870511feb72c89688e82dd74523142c0538b663e193ac2a7",
    "preprocessor_config.json": "6ebf229ee259368ce4a8d4f2fe893a72b053023710853e257253939e601f583d",
    "processor_config.json": "f8a68e865cfad115c1c2763f3d93eca7b1c622da06da2a9273eb437fb2389b6d",
}


def load_static(path):
    from safetensors.torch import load_file
    from transformers import Sam2Config, Sam2Model, Sam2Processor
    require(all(digest(path / name) == pin for name, pin in PINS.items()), "model revision")
    processor = Sam2Processor.from_pretrained(path, local_files_only=True)
    config = Sam2Config.from_pretrained(path, local_files_only=True)
    net = Sam2Model(config)
    state = load_file(path / "model.safetensors", device="cpu")
    expected = net.state_dict()
    require(len(expected) == 309 and expected.keys() <= state.keys(), "static model keys")
    net.load_state_dict({k: state[k] for k in expected}, strict=True)
    print("Loaded", len(expected), "static entries. Unused checkpoint entries", len(state) - len(expected))
    return processor, net.eval().to("cuda:0")


def capture(raw, source, model, out):
    import cv2
    from PIL import Image
    import torch
    import transformers
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    require(torch.cuda.device_count() == 1, "one visible GPU required")
    torch.cuda.set_per_process_memory_fraction(.07, 0)
    require(torch.cuda.mem_get_info()[0] >= 16 * 1024 ** 3, "insufficient headroom")
    rows = prompts(source)
    out.mkdir()
    print("PID", os.getpid(), "device", torch.cuda.get_device_name(0), flush=True)
    processor, net = load_static(model)
    raw_masks, quality, seconds, checks = [], [], [], []
    seen = {}

    @torch.inference_mode()
    def infer(image, boxes):
        require(torch.cuda.mem_get_info()[0] >= 10 * 1024 ** 3, "reduced headroom")
        start = time.perf_counter()
        batch = processor(images=image, input_boxes=[boxes], return_tensors="pt")
        require(list(batch["input_boxes"].shape) == [1, len(boxes), 4], "prompt batch")
        require(np.allclose(batch["input_boxes"][0].numpy(),
                            np.asarray(boxes) * ([1024/1920, 1024/1080] * 2), atol=.001),
                "prompt scaling")
        pred = net(pixel_values=batch["pixel_values"].to("cuda:0"),
                   input_boxes=batch["input_boxes"].to("cuda:0"), multimask_output=False)
        scores = pred.iou_scores.cpu().numpy()
        logits = pred.pred_masks
        require(list(logits.shape[:3]) == [1, len(boxes), 1] and logits.ndim == 5 and
                scores.shape == (1, len(boxes), 1) and np.isfinite(scores).all()
                and torch.isfinite(logits).all().item(), "invalid SAM output")
        small = torch.nn.functional.interpolate(logits[0].float(), (270, 480), mode="bilinear",
                                                align_corners=False)
        mask = (small[:, 0] > 0).cpu().numpy()
        elapsed = time.perf_counter() - start
        time.sleep(max(.25, elapsed))
        return mask, scores[0, :, 0], elapsed

    started = time.perf_counter()
    for index, row in enumerate(rows):
        with Image.open(prompt_path(raw, row)) as im:
            image = im.convert("RGB")
        boxes = row["boxes"]
        mask, score, elapsed = infer(image, boxes)
        if index == 0:
            alone = np.concatenate([infer(image, [b])[0] for b in boxes])
            checks.append(geometry.consistency(mask, alone, boxes))
            np.save(out / "first_solo.npy", alone, allow_pickle=False)
        key = row["sha256"]
        if key in seen:
            prior = seen[key]
            require(boxes[:2] == rows[prior]["boxes"][:2], "hand prompts changed")
            for dest, src, b in ((mask, raw_masks[prior], boxes),
                                 (raw_masks[prior], mask, rows[prior]["boxes"])):
                checks.append(geometry.consistency(dest, np.concatenate([src[:2], dest[2:]]), b))
        seen[key] = index
        raw_masks.append(mask)
        quality.append(score)
        seconds.append(elapsed)
        print("Query", index + 1, "of", len(rows), "ms", round(1000 * elapsed),
              "nonempty", int(mask.any((1, 2)).sum()), flush=True)
    require(len(checks) == 31, "consistency check count")
    np.savez_compressed(out / "capture.npz", mask=raw_masks, score=quality, seconds=seconds)
    info = dict(rows=len(rows), checks=checks, seed=SEED, prompts=digest(source / "inputs.json"),
                code=digest(Path(__file__)), helper=digest(Path(geometry.__file__)), model=PINS,
                mask=digest(out / "capture.npz"), solo=digest(out / "first_solo.npy"),
                dtype="float32", python=sys.version.split()[0], torch=torch.__version__,
                cuda=torch.version.cuda, transformers=transformers.__version__,
                device=torch.cuda.get_device_name(0), query_seconds=float(sum(seconds)),
                wall_after_load_s=time.perf_counter() - started,
                peak_allocated_mib=torch.cuda.max_memory_allocated(0) / 2**20,
                peak_reserved_mib=torch.cuda.max_memory_reserved(0) / 2**20)
    dump(out / "seal.json", info)
    print("VISOR train", str((out / "seal.json").resolve()), info, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("raw", "source", "model", "out"):
        parser.add_argument(name, type=Path)
    capture(**vars(parser.parse_args()))
