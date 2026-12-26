"""Measure token envelopes on the frozen MirrorQA processors without inference.

python -B scripts/mq47_inputs.py MQ16 MQ8 MQ37_RUN MQ31_RUN MQ32_RUN MODELS NEW
Local image-level costs remain private. Only summary.json contains aggregates.
"""
import argparse
from pathlib import Path

from mq8_data import digest, dump, pair
from mq16_fit import require
from mq30_data import plan
from mq33_inputs import rows as lower
from mq34_views import specifications, settings, MODELS
from mq34_vlm import batch, processor
from mq39_inputs import rows as hands

UNSUPPORTED = {"other", "attire", "depth_or_center", "unclear_gear"}


def bounds(lengths, kind, mandatory, cue):
    require(len(lengths) == 4 and min(lengths) > 0 and lengths[2] == lengths[3], "lengths")
    require(kind in ("hand", "lower") and (kind == "hand" or not mandatory), "scope")
    low = int(mandatory)
    high = (low+4) if kind == "hand" else 1+int(cue not in UNSUPPORTED)
    return dict(inputs=[2+2*k for k in (low, high)],
                tokens=[sum(lengths[:2])+k*sum(lengths[2:]) for k in (low, high)],
                longest=max(lengths))


def groups(base, archive, prior, first, second):
    for name, reader, args in (("lower", lower, (first, second)), ("hand", hands, (base, archive, prior))):
        smoke = {r[1]["index"] if name == "lower" else r[0] for r in reader(*args, "smoke")}
        require(len(smoke) == 20, "smoke size")
        for i, im, detail, req in reader(*args, "full"):
            if name == "lower":
                i = im["index"]
                mandatory, part = False, detail["part"]
            else:
                mandatory, part = bool(pair(detail, *im["size"])[0]), "hand"
            yield name, i, im, part, mandatory, req["cue"], i in smoke


def process(pro, r, i, im, part):
    w, h = im["size"]
    points = [[w/4, h/2], [3*w/4, h/2]]
    specs, _ = specifications(r, part, dict(example=points))
    data = batch(pro, [(i, im, spec) for spec in specs])
    grid = data["image_grid_thw"]
    merge = pro.image_processor.merge_size
    image_tokens = grid.prod(dim=1)//(merge**2)
    count = (data["input_ids"] == pro.image_token_id).sum(dim=1)
    require(len(count) == 4 and (image_tokens == count).all() and (grid == grid[0]).all()
            and (count > 0).all(), "image token alignment")
    return int(count[0]), data["attention_mask"].sum(1).tolist()


def summarize(rows):
    subset = [r for r in rows if r["pilot"]]
    require(len(subset) == 20, "missing pilot")
    def describe(items):
        result = {k: list(map(sum, zip(*(r[k] for r in items)))) for k in ("inputs", "tokens")}
        return dict(n=len(items), **result, longest=max(r["longest"] for r in items),
                    max_image=max(r["visual"] for r in items))
    smoke, full = describe(subset), describe(rows)
    return dict(smoke=smoke, full=full,
                longer=sum(r["longest"] > smoke["longest"] for r in rows),
                more_visual=sum(r["visual"] > smoke["max_image"] for r in rows))


def run(base, archive, prior, first, second, models, out):
    import torch
    torch.set_num_threads(1)
    public, _, _, parts = plan(base)
    records = list(groups(base, archive, prior, first, second))
    require(len(records) == len({r[1] for r in records}) == 609, "coverage")
    out.mkdir()
    result = {}
    for key in MODELS:
        pro = processor(models, settings(archive, key))
        details = {"lower": [], "hand": []}
        for n, (name, i, im, part, required, cue, pilot) in enumerate(records, 1):
            r = public[i]
            require(parts[i] == part and r["sha"] == im["sha"] and r["name"] == im["name"], "binding")
            visual, lengths = process(pro, r, i, im, part)
            details[name].append(dict(i=i, pilot=pilot, visual=visual, lengths=lengths,
                                      **bounds(lengths, name, required, cue)))
            if n % 100 == 0:
                print(key, n, flush=True)
        dump(out/(key+".json"), details)
        result[key] = {k: summarize(v) for k, v in details.items()}
        print(key, result[key], flush=True)
    dump(out/"summary.json", dict(forward=False, placeholder_positions=True, models=result))
    dump(out/"files.json", {f.name: digest(f) for f in out.iterdir()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "archive", "prior", "first", "second", "models", "out"):
        parser.add_argument(name, type=Path)
    run(**vars(parser.parse_args()))
