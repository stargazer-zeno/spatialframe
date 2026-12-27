"""Blind MQ87 requests for capture and independent decision sealing.

The only geometry for intervention is automatic pose given the HAKE actor box.
"""
from hashlib import sha256
from pathlib import Path

from mq8_data import digest, POSE_SHA
from mq58_pose import FIELDS
from mq60_pose import route
from mq60_capture import inputs
from mq77_inputs import load, seal
from mq77_policy import require
from mq83_mapping import geometry
from mq84_views import requests
from mq87_select import PLAN, PROTOCOL

ARMS = ("D", "N", "R", "E", "L")
PRIOR = "484c736d0d47881dea10f0817096b9b8c1b47e44c4e1a7ad70af52296fb461a8"


def rotation(i, pair):
    if not pair:
        return ("D",)
    j = i % len(ARMS)
    return ARMS[j:]+ARMS[:j]


def assemble(pose, pin):
    meta = seal(pose, pin)
    require(meta["protocol"] == PLAN == digest(PROTOCOL) and meta["weight"] == POSE_SHA, "protocol")
    jobs = load(pose/"jobs.json")
    joints = load(pose/"joints.json")
    roles = load(pose/"map.json")
    require(len(roles) == len(joints) == 68, "count")
    recreated, rows = [], []
    for i, (v, p) in enumerate(zip(roles, joints, strict=True)):
        direct = jobs[v["direct"]]
        require(set(direct) == set(FIELDS) | {"i", "points"} and direct["i"] == p["i"] == i
                and p["sha"] == direct["sha"] and not direct["points"] and
                p["evidence_verified"] is False, "automatic inputs")
        body = {k: direct[k] for k in FIELDS}
        require(route(body, i, p["joints"][9:11], recreated) == v, "routes")
        state, h, elbow, action = 0, 0, 0, None
        if v["count"] == 1:
            state = 2*v["best"]-1
        elif v["count"] == 2 and v["action"] is not None:
            j, left = v["action"]
            action = jobs[j]
            h = 1-2*left
            controls = geometry(p["joints"], direct["size"], action["points"])
            require(controls["wrist"] == h, "wrist order")
            elbow = controls["elbow"] or -1
            state = 3
        elif v["count"] == 2:
            state = 2
        rows.append(dict(state=state, h=h, elbow=elbow, action=action, direct=direct))
    require(recreated == jobs and len({r["direct"]["sha"] for r in rows}) == 68, "capture rows")
    return rows


def render(row):
    d, stamps = inputs(row["direct"])
    views = {"D": d}
    hashes = {"D": stamps}
    if row["state"] == 3:
        z, previous = requests(dict(panel="transfer", h=row["h"], im=row["action"]))
        for k in ("N", "E", "L"):
            views[k], hashes[k] = z[k], previous[k]
        views["R"] = [(v, z["N"][1-j][1]) for j, (v, _) in enumerate(z["N"])]
        hashes["R"] = [[previous["N"][j][0], sha256(t.encode()).hexdigest()]
                       for j, (_, t) in enumerate(views["R"])]
    return views, hashes


def replay_rows(prior):
    data = prior/"data"
    seal(data, PRIOR)
    refs = load(data/"views.json")[:4]
    require(len(refs) == 4 and all(r["panel"] == "source" for r in refs), "pilot source")
    return refs
