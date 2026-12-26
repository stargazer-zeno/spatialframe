"""Build anonymous MQ39 hand views and decode the sealed logits for MQ43.

Called by mq43_vlm, mq43_decide and the processor preflight. No QA labels.
"""
from pathlib import Path

import numpy as np

from mq8_data import checked, digest, pair
from mq16_fit import require, load
from mq30_data import plan
from mq34_views import specifications, margins, fingerprint
from mq34_vlm import binding
from mq39_capture import replay
from mq39_inputs import rows

CROPS = ("frame", "track", "largest", "central")
HANDS = ("original", *CROPS, "recover")


def source():
    root = Path(__file__).parent
    return {name: digest(root/("mq43_"+name+".py")) for name in ("views", "vlm")} | {
        "design": digest(root.parent/"reports/mq43_evidence/protocol.md")}


def hand_binding(key, archive, capture, mode):
    return dict(base=binding(key, archive, capture, mode), mq43=source(), part="hand")


def view(row, public, area, info):
    i, im, joints, _ = row
    require(im["sha"] == public["sha"] and im["name"] == public["name"]
            and info["subject_verified"] is False and info["fallback"] == "H"
            and set(area) == set(CROPS) == set(info["choices"]), "unbound hand")
    xy, left = pair(joints, *im["size"])
    points, side = dict(original=xy), dict(original=left)
    for name in CROPS:
        points[name] = area[name]
        side[name] = info["choices"][name].get("left_index")
    recovered = info["choices"]["track"]["recovery"]
    require(type(recovered) is bool and (not recovered or
            (not xy and points["track"] and info["original"] in ("left", "right"))), "recovery")
    use = "track" if recovered else "original"
    points["recover"], side["recover"] = points[use], side[use]
    requests, slots = specifications(public, "hand", points)
    for key, j in side.items():
        require((j is None and slots[key] is None) or
                (type(j) is int and j in (0, 1) and slots[key] is not None), "side mismatch")
    order = {k: 0 if j is None else 1-2*j for k, j in side.items()}
    return (i, im, requests, slots), order


def hands(base, archive, prior, capture):
    replay(base, archive, prior, capture)
    mode = load(capture/"metadata.json")["mode"]
    public = plan(base)[0]
    cohort = rows(base, archive, prior, mode)
    areas, info = [checked(capture, k+".jsonl", "seal.json") for k in ("anonymous", "diagnostics")]
    require(len(areas) == len(info) == len(cohort), "capture length")
    jobs, orders = zip(*(view(r, public[r[0]], a, d) for r, a, d in zip(cohort, areas, info)))
    return mode, jobs, orders


def decode(jobs, orders, records):
    require(len(jobs) == len(orders) > 0, "hand count")
    cursor, native, action = 0, [], []
    for (i, _, requests, slots), order in zip(jobs, orders):
        require(set(slots) == set(HANDS) == set(order), "scenes")
        scores = {}
        for spec in requests:
            require(cursor < len(records), "missing logit")
            rec = dict(records[cursor])
            cursor += 1
            value = rec.pop("scores")
            require(rec == fingerprint(i, spec), "prompt or position mismatch")
            scores[spec[0]] = value
        a, u = margins(requests, slots, scores)
        native.append(a)
        action.append(u)
    require(cursor == len(records), "extra logit")
    return {key: (np.array(native), np.array([u[key] for u in action]),
                  np.array([v[key] for v in orders])) for key in HANDS}
