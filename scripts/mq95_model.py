"""Fit locked per-question text baselines on the fitting images of MQ95.

python -BI scripts/mq95_model.py MQ94 FRAME PROJECTED NEW_DIR
Only hashes of original words enter the logistic model. No graph or pairing
data reach that model. Per-item outputs stay local for mq95_score.
"""
from collections import Counter
import gzip
import json
import sys
from pathlib import Path
if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from mq94_stream import digest, require
from mq94_support import write
from mq94_panels import held
from mq95_extract import fingerprint
from mq95_frame import load, MODES, verify_inputs

SEED = 20261227
BASIC = ("positive", "negative", "majority", "memory", "masked", "linear", "boxes")
ORDERS = ("first", "last")


def read(p):
    with gzip.open(p, "rt") as f:
        yield from map(json.loads, f)


def origin(base, frame, root):
    pinned = verify_inputs(base)
    plan = load(frame)
    seals = {}
    for i in range(10):
        d = root/str(i)
        meta = json.loads((d/"seal.json").read_bytes())
        require(meta["frame"] == digest(frame/"seal.json") and
                meta["source"] == pinned[i+1] and meta["code"] == digest(Path(__file__).with_name("mq95_extract.py"))
                and meta["files"] == {s: digest(d/s) for s in ("risk.gz", "inputs.gz", "gold.gz")}, "seal")
        seals[str(i)] = digest(d/"seal.json")
    return plan, seals


def examples(frame, root):
    data = {}
    for i in range(10):
        for uid, row in read(root/str(i)/"inputs.gz"):
            require(uid//1000000 == i and uid not in data and row["mode"] in MODES, "uid")
            data[uid] = row
    require(sorted(data) == json.loads((frame/"eligible.json").read_bytes()), "examples")
    return data


def outcomes(root, requested):
    result = {}
    for i in range(10):
        for uid, y in read(root/str(i)/"gold.gz"):
            if uid in requested:
                require(uid not in result and y in (-1, 0, 1), "labels")
                result[uid] = y
    require(result.keys() == requested, "missing answers")
    return result


def question_cues(tokens):
    table = {fingerprint("left"): 1, fingerprint("right"): -1}
    seq = [table[x] for x in tokens if x in table]
    return (seq[0], seq[-1]) if len(seq) == 2 and sum(seq) == 0 else (0, 0)


def memorized(keys, train, labels, default):
    tally = Counter()
    for i in train:
        tally[keys[i]] += labels[i]
    return [default if k not in tally else (1 if tally[k] >= 0 else -1) for k in keys]


def linear(documents, train, labels):
    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.linear_model import LogisticRegression
    words = CountVectorizer(ngram_range=(1, 2), binary=True, lowercase=False)
    words.fit([documents[i] for i in train])
    x = words.transform(documents)
    model = LogisticRegression(C=1., solver="liblinear", max_iter=1000, random_state=SEED)
    model.fit(x[train], [labels[i] for i in train])
    require(max(model.n_iter_) < model.max_iter, "convergence")
    return model.predict(x), np.r_[model.intercept_, model.coef_[0]], int(model.n_iter_[0])


def by_mode(data, fit_gold, mode):
    ids = sorted(k for k, v in data.items() if v["mode"] == mode)
    rows = [data[k] for k in ids]
    train = [i for i, k in enumerate(ids) if k in fit_gold and fit_gold[k]]
    labels = {i: fit_gold[ids[i]] for i in train}
    require(set(labels.values()) == {-1, 1} and all(not held(rows[i]["im"]) for i in train), "fit fold")
    majority = 1 if sum(labels.values()) >= 0 else -1
    pred, weight, steps = linear([" ".join(q["seen_words"]) for q in rows], train, labels)
    arms = dict(positive=np.ones(len(rows)), negative=-np.ones(len(rows)), majority=[majority]*len(rows),
                memory=memorized([q["text"] for q in rows], train, labels, majority),
                masked=memorized([q["template"] for q in rows], train, labels, majority),
                linear=pred, boxes=[q["geo"] for q in rows])
    if mode == "choose":
        arms["first"], arms["last"] = zip(*(question_cues(q["seen_words"]) for q in rows))
    values = np.array([arms[k] for k in BASIC+(ORDERS if mode == "choose" else ())], dtype=np.int8).T
    require(np.isin(values, [-1, 0, 1]).all(), "prediction")
    return ids, values, weight, dict(rows=len(ids), train=len(train), majority=majority,
                                    dimensions=len(weight)-1, iterations=steps)


def run(base, frame, root, out):
    import sklearn
    plan, pins = origin(base, frame, root)
    data = examples(frame, root)
    fit_gold = outcomes(root, {k for k, r in data.items() if not held(r["im"])})
    out.mkdir()
    metadata = dict(frame=digest(frame/"seal.json"), shards=pins, support=plan["support"],
                    sklearn=sklearn.__version__, source=digest(Path(__file__)), modes={})
    for mode in MODES:
        ids, values, weight, stats = by_mode(data, fit_gold, mode)
        metadata["modes"][mode] = stats
        np.savez(out/(mode+".npz"), ids=ids, values=values, weight=weight)
        print(mode, stats, flush=True)
    metadata["files"] = {p.name: digest(p) for p in out.glob("*.npz")}
    write(out/"seal.json", metadata)
    print(out.resolve(), digest(out/"seal.json"))


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
