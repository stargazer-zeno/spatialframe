"""Verify MQ91 donor closure and intersect its controls with the MQ176 branch.

python -B scripts/mq177_roster.py RUNS MQ176 NEW_PANEL
Only design records and sealed predictions are read. Outputs remain local.
"""
import argparse
from collections import Counter
from pathlib import Path
import numpy as np
from mq8_data import digest, dump
from mq30_data import plan
from mq55_geometry import choose, translate
from mq77_inputs import load, seal
from mq77_policy import require
from mq91_check import verify_design, active
from mq150_data import run, same, array
from mq176_roster import IMAGES, panel as previous
from mq176_readout import frozen
import mq177_views as views

PROTOCOL = Path(__file__).resolve().parents[1]/"reports/mq177_interaction/protocol.md"
PLAN = "61917e9cb03a00ebef2bf4a7288d86d2e708a2a46fcb52211eb4121aed4a81ae"
PANEL = "6b335289c2e49e568de1aadf0e78a72ab385dadd2ede8d5d5ab64139091e0bf1"
VOTES = "f5d8f03ef9a21a5299c52be919d7d0bdfc589b5676f4151c0689be7727e629e9"


def versions():
    require(digest(PROTOCOL) == PLAN, "design version")
    return [PLAN, PANEL, VOTES, IMAGES, digest(Path(__file__)), digest(Path(views.__file__))]


def design(rows):
    use = [i for i, r in enumerate(rows) if active(r)]
    chosen = [rows[i] for i in use]
    donors = Counter(r["donor"] for r in chosen)
    groups = Counter(r["linked"] for r in chosen)
    scope = dict(n=len(use), missing_question=sum(r["donor"] is None for r in rows),
                 missing_shift=sum(not r["dy"] for r in rows),
                 groups=len({r["group"] for r in chosen}), linked=len(groups),
                 largest=max(groups.values()), donors=len(donors), reuse=max(donors.values()),
                 parts=dict(Counter(r["part"] for r in chosen)))
    require(scope == dict(n=198, missing_question=4, missing_shift=21, groups=170, linked=49,
                          largest=20, donors=73, reuse=19, parts=dict(hand=151, foot=31, leg=16)),
            "control support")
    scope["directions"] = {p:dict(up=sum(r["part"] == p and r["dy"] < 0 for r in chosen),
                                  down=sum(r["part"] == p and r["dy"] > 0 for r in chosen))
                           for p in ("hand", "foot", "leg")}
    return use, chosen, scope


def create(root, old, out):
    version = versions()
    data = previous(old/"panel", PANEL)
    answers = frozen(old/"blind", VOTES)
    for k in ("ix", "ids", "part", "group", "sha", "h"):
        same(data[k], answers[k])
    src = run(root, "91_internvl")/"inputs"
    seal(src, IMAGES)
    rows = load(src/"rows.json")
    verify_design(plan(run(root, "16_body")), rows, load(src/"coverage.json"))
    source = {r["i"]:r for r in rows}
    candidates = [source[int(n)] for n in data["ids"][data["ix"]]]
    requests = load(old/"panel/requests.json")
    stamps = load(old/"panel/stamps.json")
    require(len(candidates) == len(stamps) == len(requests) == 223, "history")
    use, chosen, scope = design(candidates)
    pack, labels = [], []
    for pos, r in zip(use, chosen, strict=True):
        base = requests[pos]
        require(all(base[k] == r[k] for k in base) and r["h"] == data["h"][pos], "anchor")
        reason, dy = choose(r["i"], r["xy"], r["photo"]["size"])
        require(reason == "shift" and dy == r["dy"] != 0, "translation")
        row = dict(original=base, question=r["wrong"], translated=translate(r["xy"], dy))
        _, _, z = views.render(row)
        require(z["QO"] == stamps[pos], "RGB or question drift")
        pack.append(row)
        labels.append(z)
    require(len(set(v for s in labels for cell in ("QO", "QM") for v in s[cell]["rgb"])) ==
            4*views.N, "image identity")
    out.mkdir()
    dump(out/"requests.json", pack)
    dump(out/"stamps.json", labels)
    dump(out/"support.json", scope)
    np.savez_compressed(out/"index.npz", pos=use, ix=data["ix"][use], h=data["h"][use],
                        part=data["part"][data["ix"][use]],
                        **{k:[r[k] for r in chosen] for k in ("linked","dy","donor")})
    dump(out/"seal.json", dict(version=version,
         files={p.name:digest(p) for p in sorted(out.iterdir())}))
    print(scope)
    print("panel", digest(out/"seal.json"))


def panel(folder, pin):
    require(seal(folder, pin)["version"] == versions(), "panel source")
    return array(folder/"index.npz")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "old", "out"):
        cli.add_argument(name, type=Path)
    create(**vars(cli.parse_args()))
