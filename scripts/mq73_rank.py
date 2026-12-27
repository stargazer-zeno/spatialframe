"""Post-hoc, answer-free MQ73 rejection and ranking audit.

python -B scripts/mq73_rank.py MQ72 CAPTURE NEW
Compare frozen logits with prior rule choices. No new answer or tuned prompt.
"""
import argparse
from collections import Counter
from pathlib import Path
import numpy as np

from mq8_data import dump
from mq16_fit import require
from mq61_score import array
from mq73_blind import MENU, read_questions
from mq73_deploy import sealed, capture


def classify(scores, part, code):
    ids = [i for i, x in enumerate(MENU) if x[0] == part]
    ref, = [i for i in ids if MENU[i][1] == code]
    order = sorted(range(len(MENU)), key=lambda i: -scores[i])
    rank = [i for i in order if i in ids].index(ref)+1
    reject = order[0] == len(MENU)-1
    return dict(reject=reject, wrong_part=not reject and order[0] not in ids,
                reference_first=order[0] == ref,
                first_in_part=rank == 1, top_two_in_part=rank <= 2,
                tied_in_part=any(scores[i] == scores[ref] for i in ids if i != ref),
                first_except_reject=next(i for i in order if i < len(MENU)-1) == ref)


def run(old, folder, root):
    sealed(old, folder, root)
    logits, _ = capture(folder, root/"blind")
    lookup = dict(zip(read_questions(root/"blind"), logits, strict=True))
    bank = array(old/"observe/bank.npz")
    fixed = array(old/"predictions/programs.npz")
    prog = array(root/"predictions/programs.npz")
    counts, seen = {}, set()
    for i in np.flatnonzero(fixed["P"]):
        q = bank["text"][i]
        c = fixed["code"][i]
        row = classify(lookup[q], bank["part"][i], c)
        bucket = "overlap" if prog["L"][i] else "missed"
        for name in ("total", bucket, c, "distinct" if q not in seen else "repeats"):
            counts.setdefault(name, Counter()).update(n=1, **row)
        seen.add(q)
    require(counts["total"]["n"] == 160, "old coverage")
    result = dict(rows=counts, unique_rejected=int(sum(logits.argmax(1) == len(MENU)-1)),
                  rows_rejected=int(sum(prog["selected"] == len(MENU)-1)))
    require(not (root/"ranking.json").exists(), "existing audit")
    dump(root/"ranking.json", result)
    print(result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("old", "folder", "root"):
        cli.add_argument(key, type=Path)
    run(**vars(cli.parse_args()))
