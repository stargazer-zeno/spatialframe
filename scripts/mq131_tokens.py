"""Reconstruct MQ16 prompt lengths offline and verify the MQ122 high-cap ledger.

python -B scripts/mq131_tokens.py MQ16 MQ8 MQ122 MODELS RUN SELECTED_SHA
Reads original training images and processor metadata. No scores or model inference.
"""
import argparse
from hashlib import sha256
from io import BytesIO
import os
from pathlib import Path
import numpy as np
from PIL import Image

from mq8_data import digest, dump, IMAGES
from mq16_features import prompt, MODES
from mq25_data import MODELS, MQ16
from mq30_data import plan
from mq34_vlm import processor, settings
from mq61_score import array
from mq77_inputs import load, seal
from mq77_policy import require
from mq123_frozen import TABLE
from mq131_select import PANELS

same = np.testing.assert_array_equal


def count(pro, row, size, mode, kwargs, pixels, sample):
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize
    img = pro.image_processor
    img.size["shortest_edge"] = pixels[0]
    img.size["longest_edge"] = pixels[1]
    w, h = size
    factor = img.patch_size*img.merge_size
    shape = smart_resize(h, w, factor, *pixels)
    patches = img.get_number_of_image_patches(h, w)
    visual = patches//(img.merge_size**2)
    require(factor == 32 and visual*factor**2 == shape[0]*shape[1], "grid")
    chat = [dict(role="user", content=[dict(type="image"), dict(type="text", text=prompt(row, mode))])]
    text = pro.apply_chat_template(chat, tokenize=False, add_generation_prompt=True, **kwargs)
    ids = pro.tokenizer(text)["input_ids"]
    require(ids.count(pro.image_token_id) == 1, "placeholder")
    total = len(ids)-1+visual
    if sample is not None:
        item = pro(text=[text], images=[sample], padding=True, return_tensors="pt")
        same(int(item["attention_mask"].sum()), total)
        same(int((item["input_ids"] == pro.image_token_id).sum()), visual)
    return total, visual, shape


def main(source, teacher, base, models, root, pin):
    os.environ.update(CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1",
                      HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false")
    import torch
    torch.set_num_threads(1)
    folder = root/"selected"
    seal(folder, pin)
    d = array(folder/"roster.npz")
    cfg = load(folder/"coverage.json")["profiles"]
    table = {v["i"]: v for v in load(base/"tokenwork/table.json", TABLE)["rows"]}
    require(set(table) == set(d["ids"]), "historical indices")
    public = plan(source)[0]
    pro = {k: processor(models, settings(teacher, k)) for k in MODELS}
    fees = np.zeros((len(public), 2, 5), int)
    pixels = np.zeros((len(public), 2, 2), int)
    visual = np.zeros((len(public), 2), int)
    checks = 0
    for i, row in enumerate(public):
        data = (IMAGES/"images"/row["name"]).read_bytes()
        require(sha256(data).hexdigest() == row["sha"], "original image")
        with Image.open(BytesIO(data)) as im:
            size = im.size
            sample = im.convert("RGB") if i % 100 == 0 else None
        if i in table:
            require(row["sha"] == table[i]["sha"], "token lookup")
        for j, key in enumerate(MODELS):
            for m, name in enumerate(("low", "high")):
                if m and i not in table:
                    continue
                kwargs = dict(enable_thinking=False) if key == "q4" or m else {}
                for pos, mode in enumerate(MODES[:2 if m else 3]):
                    cost, v, shape = count(pro[key], row, size, mode, kwargs, cfg[key][name], sample)
                    checks += int(sample is not None)
                    fees[i, j, pos+3*m] = cost
                    if j == pos == 0:
                        pixels[i, m], visual[i, m] = shape, v
                    else:
                        same(pixels[i, m], shape)
                        same(visual[i, m], v)
                    if m:
                        same(cost, table[i]["costs"]["direct"][key][pos])
        if i % 200 == 0:
            print("Processed", i+1, flush=True)
    validation = {}
    for j, (key, name) in enumerate(MODELS.items()):
        files = load(source/name/"seal.json", MQ16[name+"/seal.json"])["files"]
        old = load(source/name/"cost.json", files["cost.json"])
        for pos, mode in enumerate(MODES[:3]):
            same([int(fees[:, j, pos].sum()), int(visual[:, 0].sum())],
                 [old[mode]["tokens"], old[mode]["visual"]])
        validation[key] = fees[:, j, :3].sum(0).tolist()
    ids = d["ids"]
    resized = (pixels[ids, 0] != pixels[ids, 1]).any(1)
    report = dict(contexts=len(public), historical_low=validation, low_visual=int(visual[:, 0].sum()),
                  matched_high=len(ids)*4, processor_samples=checks,
                  order=["native", "swap", "word", "high_native", "high_swap"], panels={})
    for p in PANELS:
        use = ids[d[p]]
        report["panels"][p] = dict(changed_size=int(resized[d[p]].sum()),
            visual_per_pass=visual[use].sum(0).tolist(), tokens=fees[use].sum(0).tolist())
    out = root/"tokens"
    out.mkdir()
    np.savez(out/"fees.npz", ids=ids, fees=fees[ids], visual=visual[ids], resized=resized)
    dump(out/"tokens.json", report)
    dump(out/"seal.json", dict(code=digest(Path(__file__)), selected=pin, source=TABLE,
         files={k: digest(out/k) for k in ("fees.npz", "tokens.json")}))
    print(report["panels"]["D"], digest(out/"seal.json"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("paths", nargs=5, type=Path)
    cli.add_argument("pin")
    args = cli.parse_args()
    main(*args.paths, args.pin)
