"""Validate sealed MQ123 sparse calls before the scorer opens training labels.

Used by mq123_score and mq123_audit. Rebuild request masks, check MQ121
counterfactuals and aggregate the per-question cost of returning to the image.
"""
from pathlib import Path

import numpy as np
from mq8_data import digest
from mq61_score import array
from mq77_inputs import load, seal
from mq77_policy import require
from mq122_score import REF
import mq122_pack as pack
import mq122_replay as replay
import mq122_tokens as tokens
import mq123_inputs as inputs

S = "dbf64ba21adffb3ea21e625cb80ec1ada465078c2bfa4ba0ba0d296f20984276"
TABLE = "2651ce68a745b9e5325358326f91ae621eed3e8c4fdcf0a3bc96ea354801ee54"
NAMES = ("q4", "q8", "iv")
same = np.testing.assert_array_equal


def request_masks(state):
    use = state != "excluded"
    return dict(S=np.zeros(len(use), bool), P=use & (state != "none"), D85=use)


def frozen(prior, base, run, selected, p, d85):
    """Match every row and fee to the proper original arm, before scoring."""
    info = seal(run/"selected", selected)
    require(info == dict(info, previous=inputs.SELECTED, plan=digest(inputs.PLAN),
                         code=digest(Path(inputs.__file__))), "selection version")
    d = array(run/"selected/masks.npz")
    seal(base/"selected", inputs.SELECTED)
    rows = load(base/"selected/rows.json")
    seal(prior/"blind", REF)
    ref = array(prior/"blind/decisions.npz")
    for name in ("ids", "part", "group"):
        same(d[name], ref[name])
    same([r["i"] for r in rows], d["ids"])
    same([r["sha"] for r in rows], ref["sha"])
    masks = request_masks(d["state"])
    same(masks["D85"], ref["side"] != 0)
    require(masks["D85"].sum() == 85, "intervention scope")
    lengths = load(base/"tokenwork/table.json", TABLE)
    table = {r["i"]: r for r in lengths["rows"]}
    extra = []
    for n, r in enumerate(rows):
        q = table[r["i"]]
        require(q["sha"] == r["sha"], "token alignment")
        extra.append([sum(q["costs"]["direct"][k]) for k in NAMES[:2]]+[int(ref["D_cost"][n])])
    d["extra"] = np.asarray(extra)
    budget = {}
    pins = dict(S=S, P=p, D85=d85)
    for name, take in masks.items():
        root = base if name == "S" else run/name
        requested = base/"selected" if name == "S" else run/"selected"/name
        blind = seal(root/"blind", pins[name])
        paid = seal(root/"paid", blind["paid"])
        require(blind["code"] == digest(Path(replay.__file__)) and
                paid["code"] == digest(Path(pack.__file__)), "decoder version")
        seal(requested, paid["selected"])
        actual = load(requested/"rows.json")
        if name != "S":
            require(actual == [inputs.alter(r, s, name) for r, s in zip(rows, d["state"], strict=True)],
                    "other changes")
        v = array(root/"blind/decisions.npz")
        same(v["ids"], d["ids"])
        same(v["kind"], [r["kind"] for r in actual])
        same(v["values"], np.where(take[:, None], ref["D_vote"], ref["KV_vote"]))
        if name == "S":
            fixed = v["costs"].copy()
        same(v["costs"][:, 0], fixed[:, 0] + take*ref["D_cost"])
        same(v["costs"][:, 1], fixed[:, 1] + 2*take*ref["tiles"])
        same(v["costs"][:, 2], fixed[:, 2] + take*ref["tiles"])
        d[name] = v["values"]
        iv = load(root/"blind/budget.json")["all"]
        q = load(root/"cost.json")
        require(q["selected"] == digest(requested/"rows.json") and q["table"] == TABLE
                and q["code"] == digest(Path(tokens.__file__)), "token binding")
        qty = int(take.sum())
        require(q["total"]["inputs"] == iv["inputs"] == 624+2*qty, "fee")
        total = [q["total"][k] for k in NAMES[:2]]+[iv["iv_tokens"]]
        delta = d["extra"][take].sum(0)
        if name == "S":
            initial = np.array(total)
        same(total, initial+delta)
        budget[name] = dict(inputs=iv["inputs"], extra_rows=qty, tokens=total, extra_tokens=delta.tolist(),
                            iv_encoded=iv["iv_encoded"], qwen_logged=q["total"]["logged"],
                            qwen_rebuilt=q["total"]["rebuilt"])
    return d, budget, pins
