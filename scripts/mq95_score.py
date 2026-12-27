"""Score the frozen MQ95 predictions and audit outcome-conditioned selection.

python -BI scripts/mq95_score.py MQ94 FRAME PROJECTED FIT SHA256 NEW_DIR
The two response formats are scored separately. Resampling uses whole images.
"""
from collections import defaultdict
import json
from pathlib import Path
import sys
if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from mq94_panels import held
from mq94_stream import digest, require
from mq94_support import write
from mq95_frame import MODES
from mq95_model import BASIC, ORDERS, SEED, examples, origin, outcomes, read
from mq95_risk import audit


def pure(a, b, slot):
    return (a["mentions"][slot] == b["mentions"][slot] and
            a["mentions"][1-slot] != b["mentions"][1-slot] and
            a["masked"][1-slot] == b["masked"][1-slot])


def macro(x, ids):
    group, j = np.unique(ids, return_inverse=True)
    count = np.bincount(j)
    return group, np.stack([np.bincount(j, v)/count for v in x.T], axis=1)


def interval(x):
    rng = np.random.default_rng(SEED)
    bs = []
    for _ in range(100):
        index = rng.integers(len(x), size=(100, len(x)))
        bs.append(x[index].mean(1))
    return 100*np.percentile(np.vstack(bs), (2.5, 97.5), axis=0)


def details(matrix, ids, names, sel):
    if not np.any(sel):
        return dict(images=0, pairs=0)
    g, means = macro(matrix[sel], ids[sel])
    return dict(images=len(g), pairs=int(sel.sum()), both=dict(zip(names, map(float, means.mean(0)))),
                correct_pair_equivalents=dict(zip(names, map(float, matrix[sel].sum(0)))))


def pair_stats(ids, y, a, b, fresh, clean, unseen, alternatives, names):
    answered = y != 0
    h = (a == y[:, 0, None]) & answered[:, 0, None]
    k = (b == y[:, 1, None]) & answered[:, 1, None]
    geo = names.index("boxes")
    sa = ((a[:, geo, None] == y) & answered).all(1)
    sb = ((b[:, geo, None] == y) & answered).all(1)
    both = np.column_stack((h & k, (sa.astype(float)+sb)/2))
    all_names = names+("repeat_box",)
    one = (h.astype(float)+k)/2
    group, score = macro(both, ids)
    _, single = macro(one, ids)
    flip = (y[:, 0] != y[:, 1]) & answered.all(1)
    same = (y[:, 0] == y[:, 1]) & answered.all(1)
    panels = dict(all=np.ones(len(ids), bool), flip=flip, same=same, fresh=fresh, clean=clean,
                  fresh_clean=fresh & clean, unseen_mentions=unseen, alternatives=alternatives)
    obs = {key: details(both, ids, all_names, sel) for key, sel in panels.items()}
    _, changes = macro(np.column_stack((flip, same, a[:, geo] != b[:, geo])), ids)
    values = score[:, geo, None]-score[:, [names.index("linear"), names.index("majority")]]
    bounds = interval(values)
    diff = {k: dict(pp=float(100*values[:, j].mean()), ci=bounds[:, j].tolist())
            for j, k in enumerate(("linear", "majority"))}
    return dict(views=obs, differences=diff, n_images=len(group),
                single=dict(zip(names, map(float, single.mean(0)))),
                change=dict(zip(("answer_flip", "answer_same", "box_change"), map(float, changes.mean(0)))),
                misses=int((~answered).sum()), box_abstain=int((a[:, geo] == 0).sum()+(b[:, geo] == 0).sum()))


def score(mode, frame, fit, data, gold, gap):
    pred = np.load(fit/(mode+".npz"))
    names = BASIC+(ORDERS if mode == "choose" else ())
    rows = {int(k): v for k, v in zip(pred["ids"], pred["values"], strict=True)}
    require(set(rows) == {k for k, v in data.items() if v["mode"] == mode}, "predictions")
    nouns, templates = set(), set()
    mapping = defaultdict(set)
    for k in rows:
        q = data[k]
        mapping[q["im"], q["text"]].add(tuple(q["objects"]))
        if not held(q["im"]):
            nouns.add(tuple(q["mentions"]))
            templates.add(q["template"])
    panel, inputs = [], set()
    for im, kind, slot, u, v, fresh in read(frame/"pairs.jsonl.gz"):
        if kind != mode or not held(im):
            continue
        a, b = data[u], data[v]
        require(a["im"] == b["im"] == im and a["template"] == b["template"] and
                a["objects"][slot] == b["objects"][slot] and
                a["objects"][1-slot] != b["objects"][1-slot], "candidate")
        changes = all(tuple(r["mentions"]) not in nouns for r in (a, b))
        multi = any(len(mapping[im, r["text"]]) > 1 for r in (a, b))
        panel.append((im, [gold[u], gold[v]], rows[u], rows[v], bool(fresh), pure(a, b, slot),
                      changes, multi))
        inputs.update((u, v))
    result = pair_stats(*map(np.asarray, zip(*panel, strict=True)), names)
    result["unique_rows"] = len(inputs)
    result["new_template_rows"] = sum(data[i]["template"] not in templates for i in inputs)
    result["unparsed_rows"] = sum(data[i]["geo"] == 0 for i in inputs)
    controls = result["differences"]
    gates = dict(fresh_clean=result["views"]["fresh_clean"]["images"] >= 630,
                 coverage=gap <= .1, gain=all(v["pp"] >= 5 and v["ci"][0] > 0 for v in controls.values()))
    result.update(gates=gates, pass_screen=all(gates.values()))
    return result


def run(base, frame, root, fit, pin, out):
    require(digest(fit/"seal.json") == pin, "prediction pin")
    frozen = json.loads((fit/"seal.json").read_bytes())
    plan, seals = origin(base, frame, root)
    require(frozen["frame"] == digest(frame/"seal.json") and seals == frozen["shards"] and
            frozen["source"] == digest(Path(__file__).with_name("mq95_model.py")) and
            all(digest(fit/p) == h for p, h in frozen["files"].items()), "fit provenance")
    data = examples(frame, root)
    gold = outcomes(root, set(data))
    risk = audit(root)
    result = {}
    for mode in MODES:
        x = score(mode, frame, fit, data, gold, risk["modes"][mode]["gap"])
        n = plan["support"]
        require(x["n_images"] == n["hold_"+mode] and
                x["views"]["all"]["pairs"] == n["hold_"+mode+"_pairs"] and
                x["views"]["fresh"]["images"] == n["hold_"+mode+"_fresh"], "support")
        result[mode] = x
        print(mode, x["gates"], x["differences"])
        print("both", x["views"]["all"]["both"])
        print("fresh clean", x["views"]["fresh_clean"]["images"], "retention gap", risk["modes"][mode]["gap"])
    out.mkdir()
    write(out/"selection.json", risk)
    write(out/"summary.json", dict(support=plan["support"], fit=frozen["modes"], results=result,
                                  seed=SEED, iterations=10000, pin=pin))
    print(out.resolve(), digest(out/"summary.json"))


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:5]), sys.argv[5], Path(sys.argv[6]))
