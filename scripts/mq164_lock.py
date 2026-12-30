"""Freeze all MQ164 actions, permutations and costs before evaluation.

python -B scripts/mq164_lock.py RUNS TEACHER NEW_DIR
Requires sealed public-training archives only. No answer files are loaded.
"""
import argparse
from pathlib import Path
import numpy as np

from mq8_data import dump, digest
from mq77_inputs import load, seal, MODELS
from mq77_policy import require
from mq83_score import BLIND
from mq150_data import run, same
import mq164_inputs as source
import mq164_policy as policy

REPORT = Path(__file__).resolve().parents[1]/"reports/mq164_replace"
PANELS = ("mirror", "transfer", "full")
CHECK = {"mirror": ((31, 14, 8), (41, 20, 14)), "transfer": ((17, 10, 8), (22, 18, 15))}


def signature():
    paths = (Path(source.__file__), Path(policy.__file__), Path(__file__), REPORT/"protocol.md")
    return {p.name: digest(p) for p in paths}


def costs(n, dual, pool, start, quality, full):
    """Model inputs only. Donor controls assume precomputed repeated views."""
    both = start+4*dual
    new = both+4*pool
    calls = dict(base=start, crop=both if full else both-2*dual, stable=both,
                 replace=new, magnitude=both, position=both, center=new, spread=new,
                 random=both, rotate=both+4*dual, matched=both+4*dual, shuffle_gap=both+4*dual)
    if not full:
        calls.update(O=start, G=start+2*dual, M=start+2*dual, N=start, R=start,
                     direct=2*n, quality=quality, old=start)
    return calls


def expand(dual, ix, base):
    z = base.copy()
    z[ix] = dual
    return z


def one(tag, m, meta, join, raw, old_cost, out):
    j = MODELS.index(m)
    full = tag == "full"
    take = meta["ix"]
    pick = join["live"][take] if full else np.ones(len(take), bool)
    local = take[pick]
    ix = join["row"][local] if full else local
    anchor = join["base"][:, j] if full else raw["L"]
    group = join["group"] if full else meta["group"]
    c, repeat = raw["C_raw"][pick], raw["D_raw"][pick]
    h, bins = meta["h"][pick], meta["match"][local]
    same(raw["h"][pick], h)
    if full:
        same(anchor[ix], raw["old"][local])
    stream = 2*PANELS.index(tag)+j
    votes, banks = policy.decide(c, repeat, h, anchor[ix], bins, stream)
    same(votes["crop"], raw["C"][local])
    actions = {k: expand(v, ix, anchor) for k, v in votes.items()}
    if not full:
        same(actions["crop"], raw["C"])
        actions.update({k: raw[k] for k in source.CONTROLS})
    if tag == "transfer":
        actions["P"] = meta["P"][:, j]
    fields = dict(ix=ix, group=group, h=h, bins=bins, color=c, repeat=repeat)
    if full:
        fields["ids"] = join["ids"]
    else:
        fields.update(sha=meta["sha"], state=meta["state"])
        if tag == "mirror":
            fields["ids"] = meta["ids"]
    prefix = tag+"_"+m
    np.savez(out/(prefix+".npz"), **fields)
    np.savez(out/(prefix+"_votes.npz"), **actions)
    pool = votes["crop"] != votes["base"]
    selected = votes["replace"] != votes["base"]
    donors = {}
    for key, bank in banks.items():
        mobile = bank["mobile"]
        donors[key] = dict(eligible=int(sum(mobile)), singleton=int(sum(~mobile)),
                           pool=int(sum(mobile & pool)), k=int(sum(mobile & selected)),
                           groups=len(set(bins[mobile])) if key == "matched" else 1,
                           expected=float(bank["chance"].sum()))
        np.savez_compressed(out/(prefix+"_"+key+".npz"), **bank)
    delta = {k: int(sum(v != anchor)) for k, v in actions.items()}
    diff = {k: int(sum(v != actions["replace"])) for k, v in actions.items()}
    if not full:
        same([delta[k] for k in ("crop", "stable", "replace")], CHECK[tag][j])
    start = 574 if full else old_cost["hand"]
    calls = costs(len(anchor), len(ix), delta["crop"], start, old_cost["quality"], full)
    if tag == "transfer":
        calls["P"] = 114
    require(set(calls) == set(actions), "cost coverage")
    return dict(n=len(anchor), groups=len(set(group)), dual=len(ix), stream=stream,
                historical_difference=int(sum(raw["L"][local] != raw["old"][local])),
                changes=delta, differences=diff, donors=donors, calls=calls,
                pool_groups=len(set(group[ix[pool]])), changed_groups=len(set(group[ix[selected]])))


def lock(root, teacher, out):
    code = signature()
    costs_old = load(run(root, "83_mapping")/"blind/seal.json", BLIND)["panels"]
    info = dict(draws=policy.DRAWS, seed=policy.SEED, panels={k: {} for k in PANELS})
    out.mkdir()
    for tag, m, meta, join, raw in source.inputs(root, teacher):
        for name in ((tag, "full") if tag == "mirror" else (tag,)):
            stats = one(name, m, meta, join, raw, costs_old[tag]["calls"], out)
            info["panels"][name][m] = stats
            print(name, m, stats["n"], "conflict", stats["changes"]["crop"],
                  "switch", stats["changes"]["replace"], "matched", stats["donors"]["matched"])
    dump(out/"coverage.json", info)
    require(code == signature() and len(list(out.iterdir())) == 31, "lock integrity")
    dump(out/"seal.json", dict(code=code, inputs=[source.TILES, source.HICO, source.FULL],
                                files={p.name: digest(p) for p in out.iterdir()}))
    print("sealed", digest(out/"seal.json"))


def frozen(folder, pin):
    s = seal(folder, pin)
    require(s["code"] == signature() and s["inputs"] == [source.TILES, source.HICO, source.FULL]
            and len(s["files"]) == 31, "seal mismatch")
    return load(folder/"coverage.json")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("paths", nargs=3, type=Path)
    lock(*cli.parse_args().paths)
