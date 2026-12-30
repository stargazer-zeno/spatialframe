"""Rebuild MQ161 observations from sealed training archives without reading answers.

Called by mq161_lock. Outputs original routes, matched measurements, body order,
and out-of-fold margins. No reference labels, images or raw depth maps required.
"""
import numpy as np

from mq8_data import checked, digest, read
from mq23_transfer import verify, PREDICTIONS
from mq30_data import components, plan
from mq32_subject import route
from mq33_inputs import rows as lower_rows
from mq33_routing import choose, regions
from mq39_track import REQUEST, link, unique, retained
from mq61_score import array
from mq72_observe import measurements
from mq77_inputs import load, seal
from mq77_policy import require, sign
from mq79_axis import stable
from mq79_prepare import parse
from mq80_depth import PARENT
from mq105_prepare import SOURCES, matched
from mq122_inputs import PHOTOS, MAPS
from mq122_policy import centers
from mq124_policy import observe
from mq132_select import keys
from mq134_select import target_link
from mq136_select import DEPTH
from mq138_policy import dispatch
from mq138_score import sealed
from mq150_data import MIRROR, run
from mq158_fit import FIT, MODELS
from mq158_replay import sealed as fit_seal
from mq158_score import PINS
from mq159_data import COLOR, validate_colors

PRIOR = "c2aaba56ea1f49fd6d8e5fd3169f5ffdedddacbffabb66578f3efa20f4f5353c"
same = np.testing.assert_array_equal
HEADS = ("multi2", "native", "body")


def roster(runs, fit):
    source = run(runs, "16_body")
    require(digest(source/"fit/seal.json") == FIT and
            digest(source/"plan/seal.json") == load(source/"fit/seal.json")["inputs"], "plan")
    rows, tags, folds, part = plan(source)
    upstream = fit_seal(fit, PRIOR)
    require(upstream["n"] == len(rows) == 1072, "fit count")
    full = run(runs, "151_binding")/"a/inputs"
    verify(full, PINS)
    old = run(runs, "138_integrated")
    d, routes, votes = sealed(old, MIRROR)
    r = routes["Full"]
    require(r == load(full/"routes.json"), "route drift")
    with np.load(full/"mirror.npz") as z, np.load(old/"blind/costs.npz") as c:
        for k in d:
            same(z[k], d[k])
        same(z["Full"], votes["Full"])
        same(z["cost_Full"], c["Full"])
        same(z["cost_Full"][:, 0], [2*int(t["kind"] in ("original", "direct", "restored")) for t in r])
        require(z["cost_Full"][:, 0].sum() == 574, "fees")
    ids = d["ids"]
    require(len(set(d["sha"])) == len(ids) == 609 and np.all(np.diff(ids) > 0)
            and ids[0] >= 0 and ids[-1] < len(rows), "panel")
    same([rows[i]["sha"] for i in ids], d["sha"])
    same([tags[i]["group"] for i in ids], d["source"])
    same(keys([rows[i] for i in ids]), d["prompt"])
    same(components(rows, tags)[ids], d["group"])
    same(part[ids], d["part"])
    require(len(set(d["group"])) == len(set(zip(d["group"], folds[ids]))) == 484, "group")
    d.update(fold=folds[ids], kind=np.array([t["kind"] for t in r]), base=votes["Full"][:, :2])
    require(np.all(abs(d["base"]) == 1), "unexpected missing base")
    original = d["kind"] == "original"
    require(original.sum() == 223 and ((~original) & (d["part"] == "hand")).sum() == 68, "branch")
    bank = run(runs, "69_agent")/"data"
    meta = load(bank/"seal.json", COLOR)
    for name in ("meta.npz", "q4_mirror.npz", "q8_mirror.npz"):
        require(digest(bank/name) == meta["files"][name], "color bank")
    z = array(bank/"meta.npz")
    ix = np.argsort(z["ids"])
    for k in ("ids", "part", "group"):
        same(d[k], z[k][ix])
    order = np.array([t["order"] for t in r])
    d["h"] = np.where(original, order, 0)
    for j, m in enumerate(MODELS):
        with np.load(bank/(m+"_mirror.npz")) as f:
            screen = f["screen"][ix][original]
            validate_colors(screen, f["h"][ix][original], order[original], d["base"][original, j])
            d[m+"_screen"] = np.zeros((609, 2))
            d[m+"_screen"][original] = screen
        with np.load(fit/(m+".npz")) as f:
            for k in HEADS:
                require(f[k].shape == (len(rows),) and np.isfinite(f[k]).all(), "margin")
                d[m+"_"+k] = f[k][ids]
    return d, r, rows, tags


def depth_bank(runs):
    """Use fixed, independently replayed differences, never reopen per-image maps."""
    root, cross = run(runs, "79_axis"), run(runs, "80_depth")/"freeze"
    pin = seal(root/"decisions", PARENT)
    require(pin["data"] == PHOTOS and pin["capture"] == MAPS and
            seal(cross, DEPTH)["parent"] == PARENT, "depth source")
    seal(root/"data", PHOTOS)
    a = array(root/"decisions/decisions.npz")
    b = array(cross/"cues.npz")
    for key in ("camera", "ix"):
        same(a[key], b[key])
    same(b["mult"], a["polarity"]*a["h"])
    same(b["C"], stable(*a["camera"].T))
    result = {}
    for j, (im, p) in enumerate(zip(load(root/"data/images.json"),
                                    load(root/"data/pair.json"), strict=True)):
        require(p["i"] == a["ix"][j], "depth row")
        result[im["sha"]] = (im["size"], p["centers"], a["camera"][j],
                             int(a["h"][j]), int(a["polarity"][j]))
    require(len(result) == 91, "depth panel")
    return result


def depth_check(pair, xy, size, h, polarity):
    dims, old, signals, order, pol = pair
    require(size == dims and h == order and pol == polarity and abs(pol*h) == 1, "depth identity")
    same(xy, old)
    a, b = (int(v) for v in sign(np.asarray(signals))*pol*h)
    state = "zero" if not a*b else "same" if a == b else "opposite"
    return state, a if state == "same" else 0


def check_route(q, part, frame, size, raw, rec, bank):
    """Independently reconstruct the full ledger. Depth uses the archived two margins."""
    code, _, _, _, votes = observe(q, frame, size)
    h = measurements(frame, size, part)[0]
    pol = parse(q)[1] if code == "depth" and part != "hand" else 0
    if h and not votes[0] and pol:
        xy = centers(frame, size, part)
        state, value = depth_check(bank[raw["sha"]], xy, size, h, pol)
        expected = dict(kind="depth" if value else "original", vote=value, order=1 if value else h,
                        xy=[] if value else xy, use=dict(frame=1, depth=2, detector=0, boxes=[]))
    else:
        def unexpected():
            raise ValueError("unexpected depth request")
        expected = dispatch(q, part, size, frame, unexpected, lambda req: raw["det"],
                            lambda j, box: raw["joints"][j])
        state = "not_requested"
    require(rec == expected, "Full call or vote mismatch")
    return code, state


def relation(first, second, identity, linked):
    if not identity:
        return "identity_unknown"
    if not linked:
        return "target_unknown"
    if not first or not second:
        return "missing"
    return "same" if first == second else "opposite"


def details(q, part, frame, raw, rec, bank):
    hand = part == "hand"
    size = raw["boxes"][0][2:]
    cue, noun = (None, None) if hand else route(q)
    req = REQUEST if hand else dict(cue=cue, noun=noun)
    boxes, info = regions(req, raw["det"], size)
    poses = raw["joints"]
    require(raw["boxes"] == [list(b) for b in boxes] and np.shape(poses) == (len(boxes), 133, 3)
            and np.isfinite(poses).all(), "crop frame")
    code, depth = check_route(q, part, frame, size, raw, rec, bank)
    kind = rec["kind"]
    out = dict(code=code, depth=depth, confirm="not_applicable", loose="na", question="na",
               match="na", categories=0, crops=0, second=0)
    if kind == "depth":
        require(depth == "same", "depth routing")
        out.update(confirm=depth, second=rec["vote"])
    if kind == "local":
        require(not observe(q, frame, size)[4][0], "frame must have deferred")
        out.update(confirm="missing")
    if kind not in ("geometry", "original"):
        return out
    # Selection by anchor continuity never reads body order of the target.
    links = [None]+[link(frame, b, size) for b in poses[1:]]
    j, _ = unique(links, info["people"])
    out.update(categories=len(raw["det"]), crops=len(poses)-1)
    if kind == "original":
        if not j:
            out.update(match="identity_unknown")
        else:
            xy = centers(poses[j], size, part)
            alt = measurements(poses[j], size, part)[0]
            if not alt or not matched(rec["xy"], xy, size):
                out.update(match="unmatched")
            else:
                out.update(match="same" if rec["order"] == alt else "opposite")
        return out

    def compare(k):
        if not k:
            return "identity_unknown", 0, "identity_unknown"
        crop = poses[k]
        valid = (retained(frame, crop, size) == "retained" if hand
                 else target_link(frame, crop, size, part)[0] == "same")
        field, _, _, _, votes = observe(q, crop, size)
        require(code == field, "different measurement")
        second = int(votes[0])
        raw = relation(rec["vote"], second, True, True)
        return relation(rec["vote"], second, links[k]["status"] == "clear", valid), second, raw

    check, value, loose = compare(j)
    question = j if hand else choose("question", q, req, boxes, info)[0]
    out.update(confirm=check, loose=loose, question=compare(question)[0], second=value)
    return out


def evidence(runs, fit, teacher, lower, hands):
    d, routes, rows, tags = roster(runs, fit)
    bank = depth_bank(runs)
    verify(teacher, {k: PREDICTIONS[k] for k in ("pose.seal.json", "inputs.seal.json")})
    ref = {r["id"]: r["sha"] for r in checked(teacher, "public.jsonl", "inputs.seal.json")}
    joints = {r["id"]: r for r in checked(teacher, "teacher.jsonl", "pose.seal.json")}
    lower_ref = lower_rows(run(runs, "31_chains")/"run", run(runs, "32_subject")/"run", "full")
    src = {}
    for p, name in ((lower, "lower"), (hands, "hands")):
        seal(p/"data", SOURCES[name])
        for r in read(p/"data/raw.jsonl"):
            require(r["sha"] not in src, "duplicate record")
            src[r["sha"]] = r
    require(set(src) == set(d["sha"]), "pose source")
    logs = []
    for i, rec, part in zip(d["ids"], routes, d["part"], strict=True):
        sha = rows[i]["sha"]
        raw = src[sha]
        if part == "hand":
            require(raw["i"] == i, "hand index")
            key = tags[i]["id"]
            require(ref[key] == sha and raw["boxes"][0][2:] == joints[key]["size"], "teacher")
            frame = joints[key]["joints"]
        else:
            local, im, action, _ = lower_ref[raw["i"]]
            require(local == raw["i"] and im["index"] == i and im["sha"] == sha and
                    im["size"] == raw["boxes"][0][2:] and action["part"] == part and
                    action["question"] == rows[i]["question"], "lower capture alignment")
            frame = raw["joints"][0]
        logs.append(details(rows[i]["question"], part, frame, raw, rec, bank))
    d.update({k: np.array([t[k] for t in logs]) for k in logs[0]})
    require(np.sum(d["depth"] != "not_requested") == 67, "depth ledger")
    return d
