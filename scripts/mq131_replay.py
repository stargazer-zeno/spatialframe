"""Reconstruct fixed MQ131 predictions and per-item costs from training archives.

python -B scripts/mq131_replay.py MQ16 HAND43 LOWER43 MQ129 RUN FEES_SHA
No labels. M and seven original-image decisions stay private until scoring.
"""
import argparse
from hashlib import sha256
from pathlib import Path
import numpy as np

from mq8_data import digest, dump, read
from mq16_features import prompt
from mq25_data import MODELS, MQ16
from mq30_data import plan
from mq49_cross import PINS
from mq61_score import array
from mq77_inputs import load, seal
from mq77_policy import require, sign
from mq130_replay import M
import mq131_select as selection
import mq131_tokens as lengths

SLOTS = dict(N=(0,), S=(1,), E=(0, 1), W=(2,), HN=(3,), HS=(4,), H=(3, 4))
same = np.testing.assert_array_equal


def margins(scores):
    """Return original, swapped, paired and log probability ratio of side tokens."""
    z = np.asarray(scores, dtype=float)
    require(z.ndim == 3 and z.shape[0] == 3 and z.shape[2] == 6 and np.isfinite(z).all(), "MQ16 input")
    n, s = z[0, :, 1]-z[0, :, 0], z[1, :, 0]-z[1, :, 1]
    w = np.logaddexp(z[2, :, 4], z[2, :, 5])-np.logaddexp(z[2, :, 2], z[2, :, 3])
    return dict(N=n, S=s, E=(n+s)/2, W=w)


def reference(hand, lower, public, d, key):
    bank = {}
    for kind, folder in (("hand", hand), ("lower", lower)):
        pin = load(folder/"blind/seal.json", PINS[kind])["inputs"][key]["seal"]
        seal(folder/key, pin)
        for r in read(folder/key/"logits.jsonl"):
            if r["view"] not in ("choice0", "choice1"):
                continue
            j = int(r["view"][-1])
            i = r["i"]
            text = prompt(public[i], "swap" if j else "native")
            require(r["prompt_sha"] == sha256(text.encode()).hexdigest() and (i, j) not in bank,
                    "historical prompt")
            a, b = r["scores"][:2]
            bank[i, j] = (kind, a-b if j else b-a)
    out = []
    for i, p in zip(d["ids"], d["part"], strict=True):
        kind = "hand" if p == "hand" else "lower"
        require(all(bank[i, j][0] == kind for j in (0, 1)), "part binding")
        out.append([bank[i, j][1] for j in (0, 1)])
    require(len(bank) == 2*len(out), "historical roster")
    n, s = np.array(out).T
    return dict(HN=n, HS=s, H=(n+s)/2)


def costs(fees, arm):
    """One observation for each member of the fixed prompt pair or singleton."""
    return fees[:, :, list(SLOTS[arm])].sum(2)


def composite(d, use, arm):
    """Replace exactly the requested rows. Never add on top of a replaced request."""
    vote = np.where(use[:, None], d[arm], d["M"])
    tokens = np.where(use[:, None], costs(d["fees"], arm), d["base_tokens"])
    count = np.where(use, len(SLOTS[arm]), d["base_count"])
    return vote, tokens, count


def main(source, hand, lower, prior, root, pin):
    bill = seal(root/"tokens", pin)
    require(bill["code"] == digest(Path(lengths.__file__)), "billing version")
    meta = seal(root/"selected", bill["selected"])
    require(meta["plan"] == digest(selection.DESIGN) and meta["code"] == digest(Path(selection.__file__)),
            "selection changed")
    d = array(root/"selected/roster.npz")
    fee = array(root/"tokens/fees.npz")
    public = plan(source)[0]
    seal(prior/"blind/M", M)
    old = array(prior/"blind/M/votes.npz")
    for z in (fee, old):
        same(d["ids"], z["ids"])
    d.update(fee, M=old["votes"][:, :2], base_tokens=old["bill"][:, :2],
             base_count=2*(old["bill"][:, 0] > 0))
    require(d["base_count"].sum() == 624 and not d["base_count"][d["C"]].any(), "base calls")
    values = []
    for key, name in MODELS.items():
        files = load(source/name/"seal.json", MQ16[name+"/seal.json"])["files"]
        path = source/name/"scores.npy"
        require(digest(path) == files["scores.npy"], "source scores")
        z = np.load(path, allow_pickle=False)
        require(z.shape == (7, 1072, 6) and z.dtype == np.float32, "layout")
        values.append({**margins(z[:3, d["ids"], :]), **reference(hand, lower, public, d, key)})
    for arm in SLOTS:
        d[arm] = sign(np.column_stack([v[arm] for v in values]))
    same(d["H"][d["D"]], d["M"][d["D"]])
    same(costs(d["fees"], "H")[d["D"]], d["base_tokens"][d["D"]])
    budget = dict(M=dict(tokens=d["base_tokens"].sum(0).tolist(), inputs=int(d["base_count"].sum())))
    for panel in selection.PANELS:
        budget[panel] = {}
        for arm in SLOTS:
            _, tokens, count = composite(d, d[panel], arm)
            budget[panel][arm] = dict(inputs=int(count.sum()), tokens=tokens.sum(0).tolist())
    out = root/"blind"
    out.mkdir()
    np.savez(out/"pred.npz", **d)
    dump(out/"budget.json", budget)
    dump(out/"seal.json", dict(source=M, code=digest(Path(__file__)), selected=bill["selected"],
         tokens=pin, files={k: digest(out/k) for k in ("pred.npz", "budget.json")}))
    print(budget["D"], digest(out/"seal.json"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("paths", nargs=5, type=Path)
    cli.add_argument("pin")
    args = cli.parse_args()
    main(*args.paths, args.pin)
