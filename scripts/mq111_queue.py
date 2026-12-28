"""Select exactly the changed HICO P boxes and one unchanged repeat, no answer access.

python -B scripts/mq111_queue.py MQ90 MQ106 MQ110 NEW
"""
import argparse
from pathlib import Path

from mq8_data import digest
from mq77_inputs import load, seal
from mq77_policy import require
from mq106_inputs import DINO, IMAGES, save
from mq110_detect import INPUT

PLAN = Path(__file__).resolve().parents[1]/"reports/mq111_occlusion/protocol.md"
BLIND = "6fb3a8667fd4983548e68585acf751b6ee94a81a56f600ce6eb3305998be763a"
MASKS = "eb40b53a096ea0c7247ca9eb5149570c6656fe10fdb3c08fd81f9a479724a13d"


def rows(prev, sam, frozen):
    seal(prev/"replay", DINO)
    seal(frozen/"blind", BLIND)
    seal(sam/"hico", INPUT)
    old = {v["sha"]: v for v in load(sam/"hico/prompts.json")}
    images = load(prev/"requests.json", IMAGES)
    det = load(prev/"replay/decisions.json")
    choices = load(frozen/"blind/choices.json")
    for i, (im, d, c) in enumerate(zip(images, det, choices, strict=True)):
        require(im["sha"] == c["sha"] == d["sha"] and
                c["enabled"] == (im["sha"] in old), "input order")
        if not c["enabled"]:
            continue
        ref = old.pop(im["sha"])
        require(im["file"] == ref["file"] and d["boxes"][0] == ref["box"], "original prompt")
        k = c["picks"]["pose"]["P"]
        yield i, im, c, dict(ref, box=d["boxes"][k]), k
    require(not old, "missing original")


def queue(prev, sam, frozen, out):
    eligible = list(rows(prev, sam, frozen))
    control = next(i for i, _, _, _, k in eligible if k == 0)
    table = [(prompt, dict(i=i, rank=k)) for i, _, _, prompt, k in eligible if k or i == control]
    require(len(table) == 24 and len(eligible) == 244, "changed boxes")
    save(out, "hico", table, dict(choices=BLIND, protocol=digest(PLAN), control=control, changed=23))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs=4)
    queue(*parser.parse_args().paths)
