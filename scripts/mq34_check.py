"""Offline MQ34 interface test with synthetic points, actual train images, no model.

mq34_check.py MQ16 MQ8 FIRST SECOND MODELS OUTPUT_JSON
"""
from pathlib import Path
import sys

from mq8_data import dump
from mq16_fit import require
from mq30_data import plan
from mq33_inputs import rows
from mq34_views import specifications, settings, MODELS
from mq34_vlm import batch, processor


def run(base, archive, first, second, models, out):
    public, idx, _, _ = plan(base)
    smoke = {i for i, *_ in rows(first, second, "smoke")}
    jobs = []
    for j, im, act, _ in rows(first, second, "full"):
        i = im["index"]
        r = public[i]
        require(r["sha"] == im["sha"] and r["question"] == act["question"]
                and idx[i]["part"] == act["part"], "binding")
        w, h = im["size"]
        pair = [[w/4, h/2], [3*w/4, h/2]]
        for pts, n in (([], 4), (pair, 4), ([[w/4, h/3], [3*w/4, h/3]], 6)):
            specs, _ = specifications(r, act["part"], dict(frame=pair, question=pts))
            require(len(specs) == n, "deduplication")
        if j in smoke:
            jobs.extend((i, im, s) for s in specs)
    require(len(jobs) == 120, "smoke")
    result = dict(synthetic=True, forward=False, training_rows=369, images=len(smoke), models={})
    for key in MODELS:
        cfg = settings(archive, key)
        pro = processor(models, cfg)
        lengths = []
        for j in range(0, len(jobs), 4):
            data = batch(pro, jobs[j:j+4])
            lengths.extend(data["attention_mask"].sum(1).tolist())
        result["models"][key] = dict(model=cfg["model"], revision=cfg["revision"], inputs=len(lengths),
                                    tokens=[min(lengths), max(lengths)], label_tokens=cfg["ids"])
    require(not out.exists(), "existing output")
    dump(out, result)
    print(result)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
