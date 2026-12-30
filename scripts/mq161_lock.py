"""Freeze MQ161 tool inputs, prompts' split membership and all decisions.

python -B scripts/mq161_lock.py RUNS FIT158 TEACHER MQ33 MQ39 NEW_DIR
Uses only existing training observations and model outputs. Keep arrays local.
"""
import argparse
from pathlib import Path
import numpy as np

from mq8_data import digest, dump
from mq77_inputs import seal
from mq77_policy import require, sign
from mq83_score import BLIND
from mq150_data import run
from mq158_fit import MODELS
from mq161_evidence import evidence, PRIOR, same
from mq161_policy import act, inventory


def signature():
    here = Path(__file__).resolve().parent
    items = [here/("mq161_"+k+".py") for k in ("evidence", "policy", "lock")]
    items.append(here.parent/"reports/mq161_evidence/protocol.md")
    return {k.name: digest(k) for k in items}


def external(runs):
    """Freeze HICO automatic wrist and visual action outputs before the reference join."""
    root = run(runs, "83_mapping")/"blind"
    seal(root, BLIND)
    d = {}
    for panel, n in (("source", 112), ("transfer", 242)):
        with np.load(root/(panel+".npz")) as z:
            s, h = z["state"], z["hand"]
            require(len(s) == n and np.array_equal(abs(h) == 1, s == 3), "HICO pairs")
            d[panel+"_pose"] = h
        for m in MODELS:
            with np.load(root/(panel+"_"+m+".npz")) as z:
                q = s == 3
                same(z["action"][q]*h[q], z["hand"][q])
                d[panel+"_"+m] = z["action"]
    return d


def lock(runs, fit, teacher, lower, hands, out):
    before = signature()
    d = evidence(runs, fit, teacher, lower, hands)
    report = inventory(d)
    report["models"] = {}
    out.mkdir()
    np.savez(out/"observations.npz", **d)
    np.savez(out/"external.npz", **external(runs))
    for j, m in enumerate(MODELS):
        decisions, ranks = act(d["base"][:, j], d[m+"_multi2"], d[m+"_native"], d[m+"_body"],
                               d["kind"], d["confirm"], d["fold"])
        np.savez(out/(m+".npz"), **decisions)
        np.savez(out/(m+"_ranks.npz"), **ranks)
        mask = d["kind"] == "original"
        v = sign(d[m+"_screen"][mask]).prod(1)
        same(sign(d[m+"_screen"][mask].mean(1))*d["h"][mask], d["base"][mask, j])
        report["models"][m] = dict(color_same=int((v == 1).sum()), color_opposite=int((v == -1).sum()),
                                   color_tie=int((v == 0).sum()),
                                   changes={k: int((x != decisions["full"]).sum())
                                            for k, x in decisions.items()})
    require(signature() == before, "code changed")
    dump(out/"coverage.json", report)
    dump(out/"seal.json", dict(code=before, fit=PRIOR, external=BLIND,
                                files={p.name: digest(p) for p in out.iterdir()}))
    print("geometry", report["geometry"], "depth", report["depth"], "calls", report["calls"])
    print("marker check", report["markers"])
    for m, rec in report["models"].items():
        print(m, rec["changes"])
    print("sealed", digest(out/"seal.json"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("paths", type=Path, nargs=6)
    lock(*cli.parse_args().paths)
