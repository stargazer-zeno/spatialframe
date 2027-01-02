"""Replay two MQ176 captures and freeze every answer and diagnostic before scoring.

python -B scripts/mq176_readout.py RUN PANEL_PIN Q4_PIN Q8_PIN NEW_DIR
Only coverage.json is aggregate. The panel and captures must be complete.
"""
import argparse
from pathlib import Path
import numpy as np
from mq8_data import digest, dump, read
from mq77_inputs import load, seal
from mq77_policy import require, sign
from mq150_data import same, array
from mq53_vision import CAP, RESERVE
from mq176_capture import ARMS, N, PILOT, REV, IDS, WORDS, rotate, code
from mq176_roster import panel, PROTOCOL, versions
from mq176_views import scores, convert

MODELS = ("q4", "q8")
METHODS = ("Full", "L", "R", "B", "J", "U", "V")
ADD = "4e1f53502b9cc05fca7e890232b2289642f1b969cb531ce142337ce2c86ab88c"


def version():
    require(digest(PROTOCOL.with_name("contrast.md")) == ADD, "analysis version")
    return dict(layout=versions(), contrast=ADD, inference=code(), replay=digest(Path(__file__)))


def recipe(c, s, v, h):
    """Compare two palettes at fixed target and two targets at fixed palette."""
    n = len(h)
    require(c.shape == (n, 2) and s.shape == (n, 2, 2) and v.shape == (n, 4)
            and np.isfinite(s).all() and np.isfinite(c).all(), "shape")
    uv = np.column_stack([s[:, 1, 0]-s[:, 0, 0], s[:, 0, 1]-s[:, 1, 1]])
    np.testing.assert_allclose(v[:, 3], uv.mean(1), atol=1e-12, rtol=1e-12)
    out = np.column_stack([convert(v, h), sign(uv)*h[:, None]])
    j = v[:, 3]
    p = (v[:, 2]-v[:, 1])/2
    a = (uv[:, 1]-uv[:, 0])/2
    flags, measures = [], {}
    for name, sides, diff in (("L", c, None), ("RB", v[:, 1:3], p), ("UV", uv, a)):
        pair = sign(sides)
        oppose = pair.prod(1) < 0
        ties = pair.prod(1) == 0
        if diff is not None:
            same(oppose[~ties], (abs(diff) > abs(j))[~ties])
        measures[name] = dict(oppose=int(oppose.sum()), ties=int(ties.sum()),
                              agree=int((~ties & ~oppose).sum()))
        flags.append(oppose)
    measures["median_absolute"] = {k:float(np.median(abs(w))) for k, w in
                                   dict(J=j, P=p, C=a).items()}
    return out, np.column_stack(flags), measures


def replay(folder, key, pin, parent, stamps, x, column):
    record = seal(folder, pin)
    require(record["parent"] == parent and record["key"] == key and record["code"] == code()
            and set(record["files"]) == {"scores.jsonl", "pilot.json", "config.json"}, "capture")
    cfg = load(folder/"config.json")
    require(cfg["revision"] == REV[key] and cfg["key"] == key and cfg["seed"] == 20261225
            and cfg["yesno"] == IDS[key] and cfg["words"] == list(WORDS)
            and cfg["dtype"] == "bfloat16" and cfg["attention"] == "sdpa"
            and cfg["batch"] == 2 and cfg["pixels"] == [65536, 524288]
            and cfg["cap"] == CAP[key] and cfg["free"] >= CAP[key]+RESERVE, "configuration")
    rows = read(folder/"scores.jsonl")
    run = record["stats"]
    pilot = load(folder/"pilot.json")
    require(len(rows) == len(stamps) == run["n"] == N and run["inputs"] == 6*N
            and run["peak_mib"] <= CAP[key] and pilot["n"] == PILOT and
            pilot["inputs"] == 6*PILOT, "capture size")
    timing, lengths, aligned = [], [], []
    for i, (row, stamp) in enumerate(zip(rows, stamps, strict=True)):
        values = row["values"]
        require(row["i"] == i and row["stamp"] == stamp and tuple(values) == rotate(i), "requests")
        for a in ARMS:
            z = values[a]
            require(z["free_mib"] >= RESERVE and z["tokens"][0] == z["tokens"][1] > 0 and
                    z["grid"] == values["L"]["grid"] and z["grid"][0] == z["grid"][1] and
                    np.isfinite(z["seconds"]) and z["seconds"] > 0, "workload")
        aligned.append(scores(values))
        lengths.append([sum(values[a]["tokens"]) for a in ARMS])
        timing.append([values[a]["seconds"] for a in ARMS])
    c, s, margins = [np.array(block) for block in zip(*aligned, strict=True)]
    h = x["h"]
    vote, flags, info = recipe(c, s, margins, h)
    old = x["mark"][:, column]*h[:, None]
    drift = abs(c-old)
    same(sign(old.mean(1))*h, x["full"][x["ix"], column])
    same(pilot["changes"], (sign(c[:PILOT].mean(1)) != sign(old[:PILOT].mean(1))).sum())
    np.testing.assert_allclose(pilot["max_delta"], drift[:PILOT].max(), atol=1e-10)
    np.testing.assert_allclose(np.sum(timing), run["forward_s"], atol=1e-8)
    length = np.array(lengths)
    same(length % 2, np.zeros_like(length))
    fees = np.column_stack([length, length[:, 1]+length[:, 2],
                            (length[:, 1]+length[:, 2])//2, (length[:, 1]+length[:, 2])//2])
    original = x["fees"][:, 1+column]
    old_fee = int(original[x["ix"]].sum())
    total = int(original.sum())
    work = {name: dict(inputs=N*(4 if name == "J" else 2), tokens=int(fee.sum()),
                       tokens609=int(fee.sum())+total-old_fee, inputs609=574+(2*N if name == "J" else 0))
            for name, fee in zip(METHODS[1:], fees.T, strict=True)}
    info.update(work=work, seconds=dict(zip(ARMS, np.sum(timing, axis=0).tolist())),
                original_tokens=old_fee, original_tokens609=total,
                shared_items=sum(int(r["shared"]) for r in rows), stats=run, pilot=pilot,
                drift=dict(flips=int(sum(vote[:, 0] != x["full"][x["ix"], column])),
                           per_view_flips=int((sign(old) != sign(c)).sum()),
                           median_abs=float(np.median(drift)), max_abs=float(drift.max())))
    return dict(vote=vote, flags=flags, color=c, yes=s, fees=fees), info


def freeze(root, parent, q4, q8, out):
    signature = version()
    x = panel(root/"panel", parent)
    ix = x["ix"]
    stamps = load(root/"panel/stamps.json")
    report = dict(scope=load(root/"panel/scope.json"), models={})
    ans = np.repeat(x["full"][:, :, None], len(METHODS), axis=2)
    extra = []
    for col, (key, pin) in enumerate(zip(MODELS, (q4, q8), strict=True)):
        data, info = replay(root/key, key, pin, parent, stamps, x, col)
        ans[ix, col, 1:] = data.pop("vote")
        report["models"][key] = info
        extra.append(data)
    out.mkdir()
    dump(out/"coverage.json", report)
    np.savez_compressed(out/"votes.npz", **x, answer=ans,
                        **{"new_"+k:np.stack([r[k] for r in extra], axis=1) for k in extra[0]})
    dump(out/"seal.json", dict(signature=signature, panel=parent, captures=[q4, q8],
              files={p.name:digest(p) for p in sorted(out.iterdir())}))
    for k, d in report["models"].items():
        print(k, d["drift"], d["RB"], d["UV"])
    print("decision seal", digest(out/"seal.json"))


def frozen(root, pin):
    m = seal(root, pin)
    require(m["signature"] == version(), "decisions changed")
    return array(root/"votes.npz")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "parent", "q4", "q8", "out"):
        cli.add_argument(k, type=Path if k in ("root", "out") else str)
    freeze(**vars(cli.parse_args()))
