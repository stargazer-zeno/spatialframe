"""Cross-check MQ51 maps with grid_sample and inspect text-first processor inputs.

python -B scripts/mq51_audit.py BASE ARCHIVE MODELS CAPTURE MAP OUTPUT.json
No weights or answers. Outputs aggregate audit counts for the hand/lower pilots.
"""
import argparse
from itertools import product
from pathlib import Path

import numpy as np

from mq8_data import digest, dump
from mq16_fit import load, require
from mq23_transfer import verify
from mq30_data import plan
from mq33_inputs import image
from mq34_vlm import processor, settings

GRID = "5e9857300feecf15eaac8b6613d0ae6f7ee46e4219de07034ba84d6943b5680a"
MAP = "43058f7c5cf42c93709c8eda59026f731c647bb06c7215999f7997b7c1b0ac66"


def inspect_maps(row, mapped):
    import torch
    from torch.nn.functional import grid_sample
    h, w = mapped["grid"]
    require(row["i"] == mapped["i"] and [h, w] == row["grids"]["default"] and
            bool(row["xy"]) == (mapped["m"] is not None), "binding")
    if not row["xy"]:
        return
    m = mapped["m"]
    uv = torch.tensor(row["xy"], dtype=torch.float64)/torch.tensor(row["size"])
    offsets = torch.tensor(list(product([0., .25, -.25], repeat=2)), dtype=torch.float64)
    grid = (uv[:, None, :]+offsets[None, :, :]/torch.tensor([w, h]))*2-1
    basis = torch.eye(w*h, dtype=torch.float64).view(1, w*h, h, w)
    sample = grid_sample(basis, grid[None], align_corners=False, padding_mode="border")
    weights = sample[0].permute(1, 2, 0).numpy()
    actual = np.zeros((2, w*h))
    for j, slot in enumerate(m["weights"]):
        for index, value in slot.items():
            actual[j, int(index)] = value
    np.testing.assert_allclose(weights[:, 0], actual, rtol=0, atol=1e-12)
    # TV = 1 - common mass. Maximal overlap gives the worst separation.
    overlap = np.minimum(weights[0, :, None, :], weights[1, None, :, :]).sum(-1)
    np.testing.assert_allclose([1-overlap[0, 0], 1-overlap.max()], [m["tv"], m["worst"]],
                               rtol=0, atol=1e-12)


def prefix(pro, photo, question, grid):
    """Pass the question before the image. Check that token positions follow the text."""
    message = [dict(role="user", content=[dict(type="text", text=question), dict(type="image")])]
    kwargs = {"enable_thinking": False} if "enable_thinking" in pro.chat_template else {}
    text = pro.apply_chat_template(message, tokenize=False, add_generation_prompt=True, **kwargs)
    data = pro(text=[text], images=[photo], return_tensors="pt")
    ids = data["input_ids"][0].tolist()
    indices = [i for i, token in enumerate(ids) if token == pro.image_token_id]
    h, w = grid
    require(data["image_grid_thw"].tolist() == [[1, 2*h, 2*w]] and len(indices) == h*w and
            indices == list(range(indices[0], indices[0]+w*h)) and
            question in pro.tokenizer.decode(ids[:indices[0]]) and
            (data["attention_mask"] == 1).all().item(), "query or token alignment")
    return data, indices


def run(base, archive, models, capture, folder, output):
    import torch
    torch.set_num_threads(1)
    require(digest(capture/"seal.json") == GRID and digest(folder/"default.json") == MAP,
            "wrong source")
    verify(capture, load(capture/"seal.json")["files"])
    rows = load(capture/"grid.json")
    for row, mapping in zip(rows, load(folder/"default.json"), strict=True):
        inspect_maps(row, mapping)
    print("independent grid_sample pass", len(rows), flush=True)
    public = plan(base)[0]
    result = {}
    for key in ("q4", "q8"):
        pro = processor(models, settings(archive, key))
        result[key] = {}
        for group in ("lower", "hand"):
            pilot = [r for r in rows if r["pilot"] and (r["part"] == "hand") == (group == "hand")]
            require(len(pilot) == 20, "wrong pilot")
            lens = []
            for r in pilot:
                item = public[r["i"]]
                require(item["sha"] == r["sha"], "image identity")
                photo = image(dict(name=item["name"], sha=r["sha"], size=r["size"]))
                data, pos = prefix(pro, photo, item["question"], r["grids"]["default"])
                # Reverse content order for a causal control. Verify pixel identity and
                # that the image cannot attend to the question in the suffix case.
                kwargs = {"enable_thinking": False} if "enable_thinking" in pro.chat_template else {}
                msg = [dict(role="user", content=[dict(type="image"),
                                                 dict(type="text", text=item["question"])])]
                text = pro.apply_chat_template(msg, tokenize=False, add_generation_prompt=True, **kwargs)
                other = pro(text=[text], images=[photo], return_tensors="pt")
                ids = other["input_ids"][0].tolist()
                slots = [j for j, t in enumerate(ids) if t == pro.image_token_id]
                require(len(slots) == len(pos) and item["question"] in
                        pro.tokenizer.decode(ids[slots[-1]+1:]) and
                        torch.equal(data["pixel_values"], other["pixel_values"]) and
                        torch.equal(data["image_grid_thw"], other["image_grid_thw"]), "suffix control")
                lens.append((data["input_ids"].shape[1], len(pos)))
            result[key][group] = dict(n=len(pilot), available=sum(bool(r["xy"]) for r in pilot),
                total=sum(n for n, _ in lens), visual=sum(v for _, v in lens),
                longest=max(n for n, _ in lens))
        print(key, result[key], flush=True)
    dump(output, dict(rows=len(rows), positions=sum(bool(r["xy"]) for r in rows),
                      processor_only=result, suffix_equal_pixels=True, model_forward=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("base", "archive", "models", "capture", "folder", "output"):
        parser.add_argument(arg, type=Path)
    run(**vars(parser.parse_args()))
