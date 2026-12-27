"""Bind the blind text controller to MQ72 anonymous tools and freeze answers.

python -B scripts/mq73_deploy.py MQ72 CAPTURE NEW
No evaluation labels read. Saves private program decisions and visual responses.
"""
import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
import numpy as np

import mq73_capture
from mq8_data import digest, dump, read
from mq16_fit import require, load
from mq23_transfer import verify
from mq61_score import array
from mq64_data import archive
from mq72_agent import execute, answer, RULES
from mq72_observe import PARTS
from mq73_blind import PROMPT, PROTO, MENU, OBS, POL, SEED, read_questions

MODELS = ("q4", "q8")
ARMS = ("L", "M", "S", "P", "guard", "R", "F", "D")


def capture(folder, blind):
    meta = load(folder/"seal.json")
    verify(folder, meta["files"])
    require(set(meta["files"]) == {"config.json", "pilot.json", "raw.jsonl", "usage.json"}, "files")
    cfg = load(folder/"config.json")
    require(cfg["code"] == digest(Path(mq73_capture.__file__)) and
            cfg["blind"] == digest(blind/"seal.json") and cfg["revision"] == mq73_capture.REV
            and cfg["prompt"] == sha256(PROMPT.encode()).hexdigest()
            and cfg["ids"] == [[i] for i in range(32, 47)], "binding")
    raw = read(folder/"raw.jsonl")
    n = len(read_questions(blind))
    logits, tokens = [], []
    for row in raw:
        require(row["i"] == len(logits) and len(row["logits"]) == len(row["tokens"])
                == min(n-len(logits), mq73_capture.BATCH)
                and row["free_mib"] >= mq73_capture.RESERVE, "trajectory")
        logits.extend(row["logits"])
        tokens.extend(row["tokens"])
    scores = np.array(logits)
    stats = load(folder/"usage.json")
    require(scores.shape == (485, len(MENU)) and np.isfinite(scores).all() and
            stats["n"] == n and stats["tokens"] == sum(tokens)
            and stats["batches"] == len(raw), "capture")
    return scores, stats


def programs(bank, questions, logits):
    lookup = dict(zip(questions, logits.argmax(1), strict=True))
    require(set(questions) == set(bank["text"]), "question domain")
    selected = np.array([lookup[t] for t in bank["text"]])
    part, tool, _ = zip(*(MENU[i] for i in selected))
    part, tool = np.array(part), np.array(tool)
    ok = part == bank["part"]
    code = np.where(ok, tool, "reject")
    def apply(ids, strict=False):
        return np.array([execute(c, obs, strict) for c, obs in zip(ids, bank["tools"], strict=True)])
    live = apply(code)
    mixed = code.copy()
    rng = np.random.default_rng(SEED)
    for k in PARTS:
        ix = rng.permutation(np.flatnonzero((bank["part"] == k) & (live != 0)))
        mixed[ix] = code[np.roll(ix, 1)]
    return dict(selected=selected, code=code, mismatch=~ok & (tool != "reject"),
                shuffled=mixed, L=live, M=apply(code, True), S=apply(mixed)*(live != 0))


def bind(bank, prog, d):
    out = {k: d[k] for k in ("R", "P", "F", "D")}
    out["guard"] = d["M"]
    for k in ("L", "M", "S"):
        out[k] = answer(prog[k], bank["h"], d["R"])
    return out


def version(old, folder, root):
    archive(old/"observe", OBS)
    archive(old/"predictions", POL)
    return dict(old=[OBS, POL], protocol=digest(PROTO), script=digest(Path(__file__)),
                capture=digest(folder/"seal.json"), blind=digest(root/"blind/seal.json"))


def sealed(old, folder, root):
    out = root/"predictions"
    m = load(out/"seal.json")
    require(m["version"] == version(old, folder, root), "version")
    verify(out, m["files"])
    require(set(m["files"]) == {"programs.npz", "scope.json", "q4.npz", "q8.npz"}, "coverage")


def run(old, folder, root):
    info = version(old, folder, root)
    scores, stats = capture(folder, root/"blind")
    bank = array(old/"observe/bank.npz")
    fixed = array(old/"predictions/programs.npz")
    prog = programs(bank, read_questions(root/"blind"), scores)
    active = prog["L"] != 0
    scope = {}
    for part in PARTS:
        m = bank["part"] == part
        scope[part] = dict(n=int(sum(m)), choices=dict(Counter(prog["code"][m].tolist())),
            wrong_part=int(sum(m & prog["mismatch"])), live=int(sum(m & active)),
            guarded=int(sum(m & (prog["M"] != 0))), shuffled=int(sum(m & (prog["S"] != 0))),
            changed=int(sum(m & (prog["code"] != prog["shuffled"]))),
            shared=int(sum(m & active & (fixed["P"] != 0))),
            new_phrase=int(sum(m & active & ~np.isin(fixed["code"], list(RULES)))))
        print(part, scope[part])
    out = root/"predictions"
    out.mkdir()
    np.savez(out/"programs.npz", **prog)
    dump(out/"scope.json", dict(coverage=scope, usage=stats))
    for k in MODELS:
        name = k+".npz"
        answers = bind(bank, prog, array(old/"predictions"/name))
        np.savez(out/name, **answers)
    dump(out/"seal.json", dict(version=info, files={p.name: digest(p) for p in out.iterdir()}))
    sealed(old, folder, root)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("old", "folder", "root"):
        cli.add_argument(k, type=Path)
    run(**vars(cli.parse_args()))
