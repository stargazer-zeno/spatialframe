"""Bind the MQ164 blind comparison to sealed training panels for mq164_lock.

Verify candidate identity, order, source photos and historical acquisition shifts.
No labels are joined here. Only the blind MQ61 target array is decoded.
"""
from pathlib import Path
import numpy as np

from mq8_data import checked, digest, pair
from mq23_transfer import verify, PREDICTIONS
from mq30_data import plan, components
from mq61_score import array
from mq77_inputs import MODELS, load, seal
from mq77_policy import order, require, sign
from mq83_predict import PRIOR
from mq83_score import BLIND
from mq86_views import PLAN, PROTOCOL
from mq90_inputs import TIMING
from mq150_data import run, same
import mq86_decode
import mq86_policy

TILES = "735d084d10a3425cc384cb32df7408c7ea60d257ff1ea1724cca55364317ed27"
FULL = "045e16b0f586251f60ce6209271af8d05fd981e1e6a8f4aa0e580a3ee84551bd"
HICO = "0be5c393693549c9306f3fe734c7a09aba6c0882055703472395b9fb5cd381b6"
CONTROLS = ("O", "G", "M", "N", "R", "direct", "quality", "old")


def bind(root):
    tiles = run(root, "86_tiles")/"blind"
    data = run(root, "84_timing")/"data"
    early = run(root, "83_mapping")/"blind"
    timed = data.parent/"blind"
    info = seal(tiles, TILES)
    require(info["plan"] == PLAN == digest(PROTOCOL) and
            info["decoder"] == digest(Path(mq86_decode.__file__)) and
            info["policy"] == digest(Path(mq86_policy.__file__)), "MQ86")
    seal(data, info["data"])
    seal(early, BLIND)
    seal(timed, TIMING)
    return tiles, early, timed, load(data/"views.json")[4:]


def mirror(root, teacher, meta, rows):
    archive = run(root, "61_route")/"input"
    require(load(archive/"seal.json", PRIOR)["files"]["target.npz"] == digest(archive/"target.npz"),
            "target")
    src = array(archive/"target.npz")
    ids = src["ids"]
    public, tags, fold, part = plan(run(root, "16_body"))
    same(components(public, tags)[ids], src["cluster"])
    same(src["cluster"], meta["group"])
    same(src["state"], meta["state"])
    same(src["h"], meta["hand"])
    same(np.unique([public[i]["question"] for i in ids], return_inverse=True)[1], meta["block"])
    sha = np.array([public[i]["sha"] for i in ids])
    require(len(set(sha)) == len(set(tags[i]["group"] for i in ids)) == 240
            and (part[ids] == "hand").all(), "unique hand rows")
    verify(teacher, {k: PREDICTIONS[k] for k in ("pose.seal.json", "inputs.seal.json")})
    targets = {r["id"]: r["sha"] for r in checked(teacher, "public.jsonl", "inputs.seal.json")}
    poses = {r["id"]: r for r in checked(teacher, "teacher.jsonl", "pose.seal.json")}
    for r in rows:
        i = ids[r["i"]]
        key = tags[i]["id"]
        spec, swap = r["specs"]
        xy, left = pair(poses[key]["joints"], *r["im"]["size"])
        require(targets[key] == r["im"]["sha"] == public[i]["sha"] and
                spec[1:3] == swap[1:3] and spec[1].startswith(public[i]["question"]+"\n")
                and left is not None and 1-2*left == r["h"], "visual binding")
        same(xy, spec[2])
    bank = run(root, "161_evidence")/"blind"
    seal(bank, FULL)
    full = array(bank/"observations.npz")
    j = np.searchsorted(full["ids"], ids)
    same(full["ids"][j], ids)
    same(full["sha"][j], sha)
    same(full["group"][j], meta["group"])
    same(full["part"][j], part[ids])
    live = full["kind"][j] == "original"
    require(live.sum() == 172 and len(full["ids"]) == 609, "Full branch")
    same(full["h"][j[live]], src["h"][live])
    for col, m in enumerate(MODELS):
        screen = order(src[m])[live]
        same(screen, full[m+"_screen"][j[live]])
        same(sign(screen.mean(1))*src["h"][live], full["base"][j[live], col])
    keys = [(public[i]["question"], tuple(public[i]["options"]), fold[i]) for i in ids]
    match = np.array([keys.index(x) for x in keys])
    join = dict(ids=full["ids"], base=full["base"], group=full["group"], row=j, live=live)
    return dict(ids=ids, sha=sha, match=match), join


def transfer(root, meta, rows):
    bank = run(root, "163_conflict")/"blind"
    seal(bank, HICO)
    old = array(bank/"transfer.npz")
    same(old["h"], meta["hand"])
    same(old["group"], meta["group"])
    same(old["state"], meta["state"])
    require(len(set(old["sha"])) == 242, "training photos")
    for v in rows:
        i = v["i"]
        require(v["im"]["sha"] == old["sha"][i] and v["im"]["name"] == old["group"][i]
                and v["im"]["points"][0][0] < v["im"]["points"][1][0], "HICO alignment")
    return dict(sha=old["sha"], match=meta["group"], P=old["P"]), old


def inputs(root, teacher):
    tiles, early, timed, views = bind(root)
    for name in ("mirror", "transfer"):
        data = array(early/(name+".npz"))
        ix = np.flatnonzero(data["state"] == 3)
        rows = [r for r in views if r["panel"] == name]
        same(ix, [r["i"] for r in rows])
        same(data["hand"][ix], [r["h"] for r in rows])
        if name == "mirror":
            fields, join = mirror(root, teacher, data, rows)
        else:
            fields, join = transfer(root, data, rows)
        block = dict(**fields, group=data["group"], state=data["state"], ix=ix, h=data["hand"][ix])
        require(len(set(block["group"])) == (199 if name == "mirror" else 25), "groups")
        for j, m in enumerate(MODELS):
            file = name+"_"+m+".npz"
            obs = array(tiles/file)
            previous = array(early/file)
            reloaded = array(timed/file)
            same(obs["rows"], ix)
            same(obs["h"], block["h"])
            same(obs["L"], reloaded["L"])
            same(reloaded["old"], previous["hand"])
            same(obs["direct"], previous["direct"])
            same(sign(obs["C_raw"].mean(2)), obs["C_separate"])
            same(sign(obs["C_raw"].mean((1, 2)))*obs["h"], obs["C"][ix])
            use = data["state"] != 3
            same(obs["L"][use], obs["C"][use])
            drift = int(sum(obs["L"] != previous["hand"]))
            require(drift == (4 if name == "mirror" and j == 1 else 0), "historic drift")
            if name == "transfer":
                same(join["X"][:, j], obs["L"])
                same(join["D"][:, j], obs["direct"])
            else:
                mask = join["live"]
                same(join["base"][join["row"][mask], j], previous["hand"][mask])
            obs.update(quality=previous["quality"], old=previous["hand"])
            yield name, m, block, join if name == "mirror" else None, obs
