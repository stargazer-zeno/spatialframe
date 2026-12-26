"""Prepare answer-blind local position contrasts for the MQ52 pilot.

python -B scripts/mq52_inputs.py BASE ARCHIVE MODELS MQ51 NEW
Reads only frozen training prompts and grids. Summaries exclude row IDs and text.
"""
import argparse
from pathlib import Path

from mq8_data import digest, dump
from mq16_fit import load, require
from mq23_transfer import verify
from mq30_data import plan
from mq33_inputs import image
from mq34_vlm import processor, settings
from mq51_audit import prefix, GRID, MAP

NAMES = ("Q", "N", "W", "S")


def norm(text):
    return "".join(c for c in text.casefold() if c.isalnum())


def donor(i, texts, ids, part, fold, group, sha):
    same = [j for j in ids if fold[j] == fold[i] and part[j] == part[i] and
            group[j] != group[i] and sha[j] != sha[i] and norm(texts[j]) != norm(texts[i])]
    require(same, "unmatched prompt")
    return min(same, key=lambda j: (abs(len(ids[j])-len(ids[i])), j))


def controls(q, w, dot):
    require(q and w and q != w and isinstance(dot, int), "token controls")
    n = max(len(q), len(w))
    blank = [dot]*n
    q, w = (x+blank[len(x):] for x in (q, w))
    require(q != w and q != blank and w != blank, "padded prompt collision")
    return [(q, blank), (blank, blank), (w, blank), (blank, q)]


def records(base, source, pro):
    require(digest(source/"capture/seal.json") == GRID and digest(source/"map/default.json") == MAP,
            "MQ51 capture")
    verify(source/"capture", load(source/"capture/seal.json")["files"])
    rows = load(source/"capture/grid.json")
    public, idx, folds, parts = plan(base)
    text = [r["question"] for r in public]
    sha = [r["sha"] for r in public]
    group = [r["group"] for r in idx]
    enc = lambda q: pro.tokenizer.encode(q, add_special_tokens=False)
    ids = {r["i"]: enc(text[r["i"]]) for r in rows}
    dots = enc(".")
    require(len(dots) == 1 and all(not set(v).intersection(pro.tokenizer.all_special_ids)
                                   for v in ids.values()), "special tokens")
    out = []
    for row, mapping in zip(rows, load(source/"map/default.json"), strict=True):
        i = row["i"]
        require(mapping["i"] == i and row["sha"] == sha[i] and row["part"] == parts[i] and
                bool(mapping["m"]) == bool(row["xy"]) and
                mapping["grid"] == row["grids"]["default"], "row mismatch")
        j = donor(i, text, ids, parts, folds, group, sha)
        prompts = controls(ids[i], ids[j], dots[0])
        out.append(dict(i=i, pilot=row["pilot"], part=row["part"], donor=j,
                        photo=dict(name=public[i]["name"], sha=sha[i], size=row["size"]),
                        grid=mapping["grid"], uv=mapping["m"]["uv"] if mapping["m"] else None,
                        question=text[i], original=ids[i], donor_size=len(ids[j]), prompts=prompts))
    require(len(out) == 609 and sum(bool(r["uv"]) for r in out) == 435 and
            sum(r["pilot"] for r in out) == 40 and sum(bool(r["uv"]) and r["pilot"] for r in out) == 14,
            "cohort")
    return out


def batch(pro, r):
    """Insert lexical controls at the token level; no padding or changed visual input."""
    import torch
    data, pos = prefix(pro, image(r["photo"]), r["question"], r["grid"])
    ids = data["input_ids"][0].tolist()
    a, b = pos[0]-1, pos[-1]+2
    lo = a-len(r["original"])
    require(lo > 0 and ids[lo:a] == r["original"] and
            ids[a] == pro.tokenizer.convert_tokens_to_ids("<|vision_start|>") and
            ids[b-1] == pro.tokenizer.convert_tokens_to_ids("<|vision_end|>"), "template span")
    rows = [ids[:lo]+p+ids[a:b]+s+ids[b:] for p, s in r["prompts"]]
    tokens = torch.tensor(rows, dtype=torch.long)
    img = tokens == pro.image_token_id
    require(torch.equal(img, img[:1].expand_as(img)) and img[0].sum().item() == len(pos)
            and (data["mm_token_type_ids"] == (data["input_ids"] == pro.image_token_id)).all().item(),
            "modality mask")
    return dict(input_ids=tokens, mm_token_type_ids=img.long(), attention_mask=torch.ones_like(tokens),
                image_grid_thw=data["image_grid_thw"], pixel_values=data["pixel_values"])


def dry(base, archive, models, source, out):
    import torch
    torch.set_num_threads(1)
    out.mkdir()
    audit = {}
    for key in ("q4", "q8"):
        pro = processor(models, settings(archive, key))
        rows = records(base, source, pro)
        lens = {}
        for r in rows:
            if r["pilot"] or r["uv"]:
                lens[r["i"]] = batch(pro, r)["input_ids"].shape[1]
        audit[key] = {}
        for split in ("pilot", "archive"):
            subset = [r for r in rows if split == "archive" or r["pilot"]]
            chosen = [r for r in subset if r["uv"]]
            lengths = [lens[r["i"]] for r in chosen]
            result = dict(n=len(subset), pairs=len(chosen),
                          same_length=sum(len(r["original"]) == r["donor_size"] for r in chosen),
                          q_padded=sum(len(r["original"]) < r["donor_size"] for r in chosen),
                          inputs=4*len(chosen), tokens=4*sum(lengths), longest=max(lengths),
                          cells=sum(r["grid"][0]*r["grid"][1] for r in chosen))
            audit[key][split] = result
            print(key, split, result, flush=True)
        dump(out/(key+".json"), rows)
    dump(out/"summary.json", audit)
    dump(out/"seal.json", dict(code=digest(Path(__file__)), grid=GRID, mapping=MAP,
                               files={p.name: digest(p) for p in out.iterdir()}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "archive", "models", "source", "out"):
        parser.add_argument(name, type=Path)
    dry(**vars(parser.parse_args()))
