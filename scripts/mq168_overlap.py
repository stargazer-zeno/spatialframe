"""Bind MQ168 identities and compute cross-split overlap without answers.

Called by mq168_replay. Uses the sealed MQ139 fingerprint graph. Only the
aggregate table is public. A shared graph component can include indirect links.
"""
import numpy as np
from mq30_data import plan
from mq77_inputs import load, seal
from mq77_policy import require
from mq139_overlap import data
from mq145_pairs import VIEWS
from mq146_freeze import DATA, GROUP
from mq150_data import run, array, same
from mq167_lock import frozen
from mq168_fit import TRAIN

KEYS = ("sha", "pixel", "source", "legacy", "question", "prompt", *VIEWS)


def links(reference, items):
    out = {}
    for k in KEYS:
        seen = {x[k] for x in reference}
        out[k] = np.array([x[k] in seen for x in items])
    return out


def overlap(root, fit, rows, active):
    src = run(root, "139_native")
    sets, images = data(src/"data", DATA)
    require(seal(src/"group", GROUP)["data"] == DATA, "group source")
    clusters = load(src/"group/groups.json")
    for split, items in sets.items():
        for r, g in zip(items, clusters[split], strict=True):
            require(r["uid"] == g["uid"], "group membership")
            r.update(g, prompt=(r["question"], *r["options"]))
    for row, link in zip(rows, sets["test"], strict=True):
        require(all(row[k] == link[k] for k in ("key", "uid", "sha", "family", "question", "options"))
                and row["size"] == images[link["sha"]]["size"]
                and all(row["groups"][k] == link[k] for k in VIEWS), "native identity")
    public, idx, _, _ = plan(run(root, "16_body"))
    z = frozen(run(root, "167_semantic")/"blind", TRAIN)
    trained = array(fit/"training.npz")
    same(trained["keys"], [idx[i]["id"] for i in z["ids"]])
    same(trained["active"], z["active"])
    same(trained["sha"], z["sha"])
    mapping = {r["key"]: r for r in sets["train"]}
    dev, teach = [], []
    for j, i in enumerate(z["ids"]):
        r = mapping[trained["keys"][j]]
        require(r["sha"] == z["sha"][j] == public[i]["sha"] and
                r["question"] == public[i]["question"] and r["options"] == public[i]["options"],
                "training roster identity")
        dev.append(r)
        if trained["active"][j]:
            teach.append(r)
    refs = dict(fit=teach, development=dev, train=sets["train"], previous=sets["train"]+sets["dev"])
    same([len(x) for x in refs.values()], [214, 609, 2247, 2803])
    info, flags = {}, {}
    for name, subset in refs.items():
        flags = links(subset, sets["test"])
        info[name] = dict(prior=len(subset), total={k:int(sum(m)) for k,m in flags.items()},
                          active={k:int(sum(m & active)) for k,m in flags.items()})
    require(sum(flags["question"]) == 478 and sum(flags["combined"]) == 484, "prior overlap")
    return info, flags
