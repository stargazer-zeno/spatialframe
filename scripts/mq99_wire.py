"""Pin exact token IDs on CPU and count MQ91 paint changes without labels.

python -B scripts/mq99_wire.py MQ91_RUN PREP_DIR MODEL_DIR NEW_DIR
Keep ids.json with private inputs. Only publish aggregate controls.json.
"""
from collections import Counter
import hashlib
from pathlib import Path
import sys

import numpy as np

from mq8_data import digest, dump
from mq77_inputs import load, seal
from mq77_policy import require, sign
from mq91_backend import tokenizer, text_ids
from mq99_design import PLAN, PREV, specs, population, code
from mq99_prepare import template

READY = "d2911ba7986bc8e20764e153a10369fb9b1ee8839df4468964273c1f6a6c59ea"


def token_key(seqs):
    a = np.asarray(seqs, dtype="<i4")
    require(a.ndim == 2 and a.shape[0] == 8 and (a >= 0).all(), "token shape")
    require(np.all(np.count_nonzero(a[::2] != a[1::2], axis=1) == 2), "paired text")
    return hashlib.sha256(a.tobytes()).hexdigest()


def stability(items, key):
    votes = np.asarray([d["votes"][key] for d in items])
    s = np.prod(votes, axis=1)
    return dict(n=len(s), concordant=int((s == 1).sum()), reversed=int((s == -1).sum()),
                any_tie=int((s == 0).sum()))


def run(root, ready, iv, dest):
    rows, full, small = population(root)
    pins = code(("mq99_wire",))
    require(seal(ready, READY)["code"] == code(()), "preparation")
    seal(root/"decode", PREV)
    prior = load(root/"decode/decisions.json")
    conv = template(iv)
    tok = tokenizer(iv)
    tasks = load(ready/"tasks.json")
    require([t["j"] for t in tasks] == full, "order")
    keys, dist = {}, Counter()
    for t in tasks:
        j = t["j"]
        seqs = [text_ids(tok, conv, req[1], t["tiles"]) for _, _, req in specs(rows[j])]
        require(all(len(s) == t["length"] for s in seqs), "tokens")
        keys[str(j)] = token_key(seqs)
        dist[t["length"] <= 2048] += 1
    old = [prior[j] for j in full]
    require(all(d["i"] == rows[j]["i"] for j, d in zip(full, old)), "old order")
    eq, anon = [np.array([d["votes"][k] for d in old]) for k in ("EQ", "LQ")]
    require(np.array_equal(sign(np.array([d["strength"]["EQ"] for d in old])), eq), "old sign")
    stable = np.prod(eq, axis=1) == 1
    same = np.prod(anon, axis=1) == 1
    report = dict(plan=PLAN, ids_verified_offline=8*len(tasks),
                  old_explicit=stability(old, "EQ"), old_anonymous=stability(old, "LQ"),
                  both_stable=int((stable & same).sum()),
                  stable_but_opposite=int((stable & same & (eq[:, 0] != anon[:, 0])).sum()),
                  explicit_by_part={p:stability([prior[j] for j in full if rows[j]["part"] == p], "EQ")
                                    for p in ("hand", "foot", "leg")},
                  batch_eight=dist[True], batch_four=2*dist[False],
                  max_context=max(t["length"] for t in tasks), gpu_executed=False)
    dest.mkdir()
    dump(dest/"ids.json", keys)
    dump(dest/"controls.json", report)
    dump(dest/"seal.json", dict(plan=PLAN, ready=READY, code=pins,
                                files={k:digest(dest/k) for k in ("ids.json", "controls.json")}))
    print(report, digest(dest/"seal.json"))


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
