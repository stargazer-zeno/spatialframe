"""MQ150 evidence reader. Used by mq150_run to align frozen training predictions.

Inputs are existing sealed runs. Outputs contain scores and split metadata only.
Historical HICO membership is conditioned on the original cohort selection.
"""
from pathlib import Path

import numpy as np

from mq8_data import read
from mq30_data import plan
from mq61_score import array
from mq77_inputs import load, seal, SEALS, MAP, MODELS, capture
from mq77_policy import order, sign, require
from mq90_score import LOCKED, SIZES
from mq101_audit import PINS
from mq138_policy import PAID
from mq138_score import sealed

MIRROR = "6b7d2f1033c504eb37f233dff69412a6686e0f956d757fca9f6d058328cfd05b"
HICO = "ade3e41f9ce44e3b8c6b6d4583936a40795f42e8a3b934f6e48acdf9345901ab"
CROSS = "b4f18b834568a76117925fc12b5b02a9a6dcaf5b31e99393e1269cd5a726e46f"
CAP = ("7baa20dfe21527a66260c6a028c09ecfc7a8af9e049bffc825411b7ea53613f5",
       "ba244de983d03c002a60f30c551f41ff3255d46fe6bddc520e309ef5897b6935")
same = np.testing.assert_array_equal


def run(root, tag):
    paths = list(Path(root).glob("*_mq"+tag))
    require(len(paths) == 1, "expected one archive for "+tag)
    return paths[0]


def pack(d, x, a, tool, pair, margins, **index):
    n = len(a)
    require(d.shape == x.shape == a.shape == (n, 2) and tool.shape == pair.shape == (n,),
            "aligned model columns")
    require(np.isin([d, x, a], (-1, 0, 1)).all() and np.isin(tool, (-1, 0, 1)).all(), "vote")
    active = tool != 0
    same(a[active], np.repeat(tool[active, None], 2, axis=1))
    raw, marked = np.transpose(np.asarray(margins), (1, 2, 0, 3))
    require(raw.shape == marked.shape == (n, 2, 2), "model and order axes")
    same(sign(raw.mean(-1)), d)
    same(sign(marked.mean(-1))[active], x[active])
    return dict(D=d, X=x, A=a, active=active, pair=pair, raw=raw, marked=marked, **index)


def mirror(root):
    d, rows, votes = sealed(run(root, "138_integrated"), MIRROR)
    src = run(root, "69_agent")/"data"
    seal(src, PINS["body"])
    ix = np.argsort(array(src/"meta.npz")["ids"])
    ids = d["ids"]
    same(array(src/"meta.npz")["ids"][ix], ids)
    public, _, fold, part = plan(run(root, "16_body"))
    same(d["part"], part[ids])
    same(d["sha"], [public[i]["sha"] for i in ids])
    group, fold = d["group"], fold[ids]
    require(len(set(group)) == len(set(zip(group, fold))) == 484 and len(set(fold)) == 4, "split")
    scores = []
    for m in MODELS:
        z = array(src/(m+"_mirror.npz"))
        h, direct = z["h"][ix], z["direct"][ix]
        if scores:
            same(h, first)
        first = h
        scores.append((direct, np.where(h[:, None], z["screen"][ix]*h[:, None], direct)))
    tool = np.array([r["vote"] if r["kind"] not in PAID else 0 for r in rows["Full"]])
    return pack(*(votes[k][:, :2] for k in ("D", "X", "Full")), tool, h != 0, scores,
                ids=ids, sha=d["sha"], group=group, fold=fold, part=d["part"])


def streams(root):
    first, second, last = [run(root, t) for t in ("57_factor", "58_cross", "60_transfer")]
    sources = [load(p/"score/seal.json", pin) for p, pin in zip((first, second, last), SEALS)]
    loc = (first/"blind/seal.json", second/"geometry/jobs.json", last/"pose/jobs.json")
    sizes = (112, len(load(loc[1])), len(load(loc[2])))
    links = [load(p/"map.json", pin) for p, pin in zip((second/"geometry", last/"pose"), MAP)]
    out = {k: [] for k in SIZES}
    crossed = run(root, "87_crossed")
    path = Path((crossed/"capture.path").read_text().strip())
    require(path.resolve().parent == crossed.resolve(), "crossed run")
    for model, stamp in zip(MODELS, CAP, strict=True):
        records = []
        for i, tag in enumerate(("57", "58", "60")):
            pin = sources[i]["captures" if i == 2 else "source"][model]
            values, _, revision = capture(run(root, tag+"_"+model+"_train")/"run",
                                          pin, model, loc[i], sizes[i])
            if records:
                require(revision == initial, "revision drift")
            initial = revision
            records.append(values)
        f, s, t = records
        pair = [v["refs"]["R"][0] for v in links[0] if v["refs"]["R"] is not None]
        out["source"].append((order(f[:, :2], True), order(s[pair])))
        pair = [v["action"][0] for v in links[1] if v["count"] == 2 and v["action"] is not None]
        out["transfer"].append((order(t[[v["direct"] for v in links[1]], :2], True), order(t[pair])))
        seal(path/model, stamp)
        rows = read(path/model/"scores.jsonl")
        same([v["i"] for v in rows], np.arange(68))
        out["crossed"].append((order([v["arms"]["D"]["scores"] for v in rows], True),
                               order([v["arms"]["L"]["scores"] for v in rows if "L" in v["arms"]])))
    return out


def hico(root):
    src, prior = run(root, "128_hico"), run(root, "90_grounding")
    info = seal(src/"blind", HICO)
    seal(src/"selected", info["selected"])
    seal(prior/"locked", LOCKED)
    cross = run(root, "142_external")/"cross"
    seal(cross, CROSS)
    near = {r["hico"] for r in load(cross/"pairs.json")}
    scores = streams(root)
    panels = {k: [] for k in SIZES}
    for r, b, v in zip(load(src/"selected/routes.json"), load(prior/"locked/decisions.json"),
                       load(src/"blind/outputs.json"), strict=True):
        items = panels[b["panel"]]
        require(r["sha"] == b["sha"] == v["sha"] and len(items) == v["i"] == b["i"]
                and b["panel"] == v["panel"] and r["name"] == b["name"], "row mismatch")
        same([b[m]["L"] for m in MODELS], [v["fallback"][m] for m in MODELS])
        items.append((r, b, v))
    result = {}
    for panel, items in panels.items():
        sha = np.array([r["sha"] for r, _, _ in items])
        group = np.array([r["name"] for r, _, _ in items])
        require((len(set(sha)), len(set(group))) == SIZES[panel], "panel size")
        h = np.array([r["h"] for r, _, _ in items])
        tool = np.array([r["slot"] for r, _, _ in items])
        pair = h != 0
        require(pair[tool != 0].all(), "shared geometry without candidates")
        margins = []
        for raw, screen in scores[panel]:
            x = raw.copy()
            x[pair] = screen*h[pair, None]
            margins.append((raw, x))
        d = np.array([[b[m]["D"] for m in MODELS] for _, b, _ in items])
        x = np.array([[b[m]["L"] for m in MODELS] for _, b, _ in items])
        a = np.array([[v["answers"][m]["P"] for m in MODELS] for _, _, v in items])
        same(a, np.where(tool[:, None], tool[:, None], x))
        same(sign(np.stack([z.mean(1) for _, z in margins], axis=1))[pair], x[pair])
        result[panel] = pack(d, x, a, tool, pair, margins, sha=sha, group=group,
                             near=np.isin(sha, list(near)))
    photos = [s for z in result.values() for s in z["sha"]]
    require(len(set(photos)) == 422 and near <= set(photos), "HICO identity")
    affected = set(np.concatenate([z["group"][z["near"]] for z in result.values()]))
    for z in result.values():
        z["clean"] = ~np.isin(z["group"], list(affected))
    return result
