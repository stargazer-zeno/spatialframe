"""Score locked MQ129 votes against 609 training answers with exact matched controls.

python -B scripts/mq129_score.py MQ16 MQ121 MQ124 RUN BLIND_PIN NEW_JSON
Validate all votes and IV token charges before opening the training answer file.
"""
import argparse
from pathlib import Path

import numpy as np
from mq8_data import digest, dump
from mq61_score import array
from mq77_inputs import seal
from mq77_policy import require
from mq101_audit import answers, SEED, REPS
from mq118_score import assignment
from mq121_score import summary
from mq122_policy import FREE
from mq122_score import REF
from mq123_frozen import NAMES
from mq124_score import compare
import mq129_replay as replay

M_PIN = "0802f8aa0816aed72080e61c4c6bf030d45dcafec61bb6b95cadae5cdf0d1638"
same = np.testing.assert_array_equal


def frozen(history, prior, root, pin):
    locks = seal(root/"blind", pin)["files"]
    seal(prior/"blind", M_PIN)
    base = array(prior/"blind/votes.npz")
    seal(history/"blind", REF)
    ref = array(history/"blind/decisions.npz")
    d = array(root/"selected/selection.npz")
    for key in ("ids", "part", "group", "h"):
        same(d[key], ref[key])
    same(d["ids"], base["ids"])
    same(d["active"], np.isin(d["kind"], FREE))
    same(d["chosen"], replay.selection.rank(d["kind"], d["scores"])[0])
    same(d["active"], base["M_cost"][:, 0] == 0)
    single = ref["side"] != 0
    full = np.where(single[:, None], ref["D_vote"], ref["AV_vote"])
    iv = np.where(single, ref["D_cost"], ref["AV_cost"])
    selected = digest(root/"selected/seal.json")
    info = seal(root/"selected", selected)
    require(info["plan"] == digest(replay.selection.PLAN), "plan")
    for arm in replay.ARMS:
        folder = root/"blind"/arm
        meta = seal(folder, locks[arm+"/seal.json"])
        require(meta["arm"] == arm and meta["selected"] == selected and
                meta["code"] == digest(Path(replay.__file__)), "policy mismatch")
        v = array(folder/"votes.npz")
        take = replay.mask(d, arm)
        same(v["ids"], d["ids"])
        same(v["votes"], np.where(take[:, None], full, base["M"]))
        same(v["bill"][:, 2], iv*(~d["active"] | take))
        same(v["bill"][~take, 2:], base["M_cost"][~take])
        d[arm], d[arm+"_bill"] = v["votes"], v["bill"]
    same(d["U_bill"], np.where(d["chosen"][:, None], d["All_bill"], d["M_bill"]))
    return d


def partition(d):
    strata = {}
    for k in FREE:
        for p in ("hand", "foot", "leg"):
            ix = np.flatnonzero((d["kind"] == k) & (d["part"] == p))
            if len(ix):
                strata[k+"_"+p] = (ix, int(d["chosen"][ix].sum()))
    same(np.sort(np.concatenate([ix for ix, _ in strata.values()])), np.flatnonzero(d["active"]))
    return strata


def matched(metric, groups, chosen):
    res = assignment(metric, groups, chosen)
    del res["counts"]
    return res


def tally(d, y, take):
    base = d["M"][take]
    after = d["All"][take]
    wrong = base != y[take, None]
    hit = after == y[take, None]
    gain, harm = wrong & hit, ~wrong & ~hit
    return dict(n=int(take.sum()), wrong=wrong.sum(0).tolist(), gain=gain.sum(0).tolist(),
                harm=harm.sum(0).tolist(), unanswered=(after == 0).sum(0).tolist(),
                net=(gain.sum(0)-harm.sum(0)).tolist(), extra=d["All_bill"][take].sum(0).tolist())


def score(d, y):
    strata = partition(d)
    groups = list(strata.values())
    active, chosen = d["active"], d["chosen"]
    wrong = d["M"] != y[:, None]
    same(wrong[active], np.repeat(wrong[active, :1], 3, axis=1))
    hit = d["All"] == y[:, None]
    gain, harm = (wrong & hit).astype(int), (~wrong & ~hit).astype(int)
    rand = dict(found=matched(wrong[:, 0].astype(int), groups, chosen))
    oracle = {}
    for j, model in enumerate(NAMES):
        rand[model] = {k: matched(a[:, j], groups, chosen)
                       for k, a in dict(net=gain-harm, gain=gain, harm=harm).items()}
        oracle[model] = dict(matched=sum(min(k, int(gain[ix, j].sum())) for ix, k in groups),
                             unrestricted=int(gain[active, j].sum()))
    extra = sum(d["All_bill"][ix].mean(0)*k for ix, k in groups)
    rand["expected_extra"] = dict(zip(replay.BILL, np.round(extra, 4).tolist(), strict=True))
    panels = dict(eligible=active, **{k: d["kind"] == k for k in FREE},
                  **{p: active & (d["part"] == p) for p in ("hand", "foot", "leg")})
    for k, (ix, _) in strata.items():
        panels[k] = np.isin(np.arange(len(y)), ix)
    return dict(n=len(y), groups=len(set(d["group"])), seed=SEED, replicas=REPS, models=NAMES,
                bill_fields=replay.BILL, totals={a: summary(d[a], y) for a in replay.ARMS},
                versus_M={a: compare(d["M"], d[a], y, d["group"], ci=True) for a in ("U", "All")},
                reviews={k: dict(U=tally(d, y, chosen & v), All=tally(d, y, v)) for k, v in panels.items()},
                random=rand, oracle_net=oracle)


def main(source, history, prior, root, pin, out):
    d = frozen(history, prior, root, pin)
    y, photos = answers(source, d["ids"])
    require(len(photos) == 609, "photo count")
    res = score(d, y)
    same(res["totals"]["M"]["correct"], [473, 480, 468])
    dump(out, res)
    print(res["totals"], res["reviews"]["eligible"], res["oracle_net"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "history", "prior", "root", "pin", "out"):
        cli.add_argument(name, type=str if name == "pin" else Path)
    main(**vars(cli.parse_args()))
