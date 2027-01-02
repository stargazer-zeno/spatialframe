"""Join MQ179 captures to the exact MQ178 QO and freeze label-free outputs.

python -B scripts/mq179_readout.py OLD RUN PANEL_PIN Q4_PIN Q8_PIN NEW_DIR
Only coverage.json is public. Scores, answers and the panel remain local.
"""
import argparse
from pathlib import Path
import numpy as np
from mq8_data import digest, dump, read
from mq53_vision import CAP, RESERVE
from mq77_inputs import load, seal
from mq77_policy import require, sign
from mq150_data import array, same
from mq178_readout import frozen as previous
from mq176_views import REV, IDS
from mq177_readout import decode
from mq179_views import N, CELLS, schedule
from mq179_capture import code, PILOT
from mq179_roster import panel, VOTES, PANEL, versions

METHODS = ("L", "R", "B", "J")
MODELS = ("q4", "q8")
EDGES = {"question_O":(0,1), "question_C":(2,4), "question_T":(3,5),
         "position_Q":(2,3), "position_G":(4,5), "original_QC":(0,2), "original_QT":(0,3),
         "original_GC":(1,4), "original_GT":(1,5)}


def signature():
    return dict(layout=versions(), capture=code(), readout=digest(Path(__file__)))


def changes(answer):
    require(answer.shape[1:] == (6,4) and np.isin(answer, [-1,0,1]).all(), "vote dimensions")
    result = {}
    for name, (a, b) in EDGES.items():
        product = answer[:, a]*answer[:, b]
        result[name] = {k:dict(opposite=int((v < 0).sum()), same=int((v > 0).sum()),
                               unresolved=int((v == 0).sum()))
                        for k, v in zip(METHODS, product.T, strict=True)}
    return result


def configuration(folder, model, pin, parent, prev):
    record = seal(folder, pin)
    require(record["key"] == model and record["parent"] == parent and record["code"] == code()
            and set(record["files"]) == {"scores.jsonl","config.json","pilot.json"}, "source")
    cfg, pilot = load(folder/"config.json"), load(folder/"pilot.json")
    for k in ("key","model","ids","words","yesno","seed","batch","pixels","revision","dtype",
              "attention","metadata","torch","cuda","transformers","pillow","numpy","python","cap"):
        require(cfg[k] == prev[k], "historical conditions "+k)
    require(cfg["revision"] == REV[model] and cfg["yesno"] == IDS[model]
            and cfg["free"] >= CAP[model]+RESERVE, "capture conditions")
    stats = record["stats"]
    require(stats["n"] == N and stats["inputs"] == 30*N and stats["peak_mib"] <= CAP[model]
            and pilot["n"] == PILOT and pilot["inputs"] == 30*PILOT, "run length")
    return dict(stats=stats, pilot=pilot)


def replay(old, root, index, parent, model, pin, votes, j):
    oldpin = load(old/"blind/seal.json", VOTES)["captures"][j]
    seal(old/model, oldpin)
    meta = configuration(root/model, model, pin, parent, load(old/model/"config.json"))
    new = read(root/model/"scores.jsonl")
    history = read(old/model/"scores.jsonl")
    stamps = load(root/"panel/stamps.json")
    require(len(new) == len(stamps) == N and len(history) == 128, "coverage")
    margins, tokens, times = [], [], []
    for i, (row, z, pos) in enumerate(zip(new, stamps, index["pos"], strict=True)):
        anchor, results = history[pos], row["values"]
        require(row["i"] == i and anchor["i"] == pos and z == row["stamp"]
                and z["QO"] == anchor["stamp"], "render order")
        expected = schedule(i)
        require(tuple(results) == tuple(expected) and
                all(tuple(results[k]) == v for k,v in expected.items()), "schedule")
        blocks = dict(QO=anchor["values"], **results)
        parsed = [decode(blocks[c], blocks["QO"]["L"]["grid"]) for c in CELLS]
        m, t, sec = zip(*parsed, strict=True)
        same(t[0],t[2])
        same(t[0],t[3])
        same(t[1],t[4])
        same(t[1],t[5])
        margins.append(m)
        tokens.append(t)
        times.append(sec)
    # Map to anatomical side once, same wrists in all six conditions.
    body = np.array(margins)*index["h"][:,None,None]
    result = sign(body)
    same(result[:,0],votes["votes"][index["ix"],j,5:9])
    same(np.array(margins)[:,0],votes["margins"][index["pos"],j])
    cost, total = np.array(tokens), np.array(times)
    np.testing.assert_allclose(total[:,1:].sum(), meta["stats"]["forward_s"], atol=1e-8)
    meta["shared"] = sum(int(r["shared"]) for r in new)
    meta["changes"] = changes(result)
    meta["work"] = {}
    for a, cell in enumerate(CELLS):
        response = {}
        for b, k in enumerate(METHODS):
            sl = slice(1,None) if k == "J" else b
            response[k] = dict(inputs=(4 if k == "J" else 2)*N, tokens=int(cost[:,a,sl].sum()),
                               forward_s=float(total[:,a,sl].sum()))
        meta["work"][cell] = response
    return body, cost, meta


def freeze(old, root, parent, q4, q8, out):
    index = panel(root/"panel", parent)
    votes = previous(old/"blind", VOTES)
    require(load(old/"blind/seal.json")["parent"] == PANEL, "previous design")
    same(votes["ix"][index["pos"]],index["ix"])
    for k in ("h","group","sha","clean"):
        same(votes[k][index["ix"]],index[k])
    report = dict(scope=load(root/"panel/support.json"), models={})
    margins, fees = [], []
    for j,(model,pin) in enumerate(zip(MODELS,(q4,q8), strict=True)):
        body, cost, meta = replay(old, root, index, parent, model, pin, votes, j)
        margins.append(body)
        fees.append(cost)
        report["models"][model] = meta
        print(model, meta["changes"]["question_O"])
    out.mkdir()
    arr = np.stack(margins,1)
    np.savez_compressed(out/"votes.npz", **index, margins=arr, answer=sign(arr),
                        fees=np.stack(fees,1))
    dump(out/"coverage.json", report)
    dump(out/"seal.json", dict(source=signature(), parent=parent, captures=[q4,q8],
         files={p.name:digest(p) for p in sorted(out.iterdir())}))
    print("decision seal",digest(out/"seal.json"))


def frozen(folder, pin):
    require(seal(folder,pin)["source"] == signature(), "source drift")
    return array(folder/"votes.npz")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("old","root","parent","q4","q8","out"):
        p.add_argument(key,type=Path if key in ("old","root","out") else str)
    freeze(**vars(p.parse_args()))
