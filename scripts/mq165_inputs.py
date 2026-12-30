"""Bind MQ165 to original training response streams, without joining outcome data.

Called by mq165_lock. Return both prompt orders, exact grouping keys and raw logits.
"""
from hashlib import sha256
from pathlib import Path
import numpy as np
from mq8_data import read, digest
from mq30_data import plan
from mq34_views import settings
from mq57_capture import SUFFIX
from mq77_inputs import seal, load, MODELS, MAP, SEALS, VIEWS, capture
from mq77_policy import sign, order, require
from mq83_score import BLIND
from mq83_predict import PRIOR
from mq84_capture import DATA
from mq84_views import prompts
from mq85_views import history, texts, PREVIOUS
from mq86_decode import HISTORY
from mq150_data import run, array, same
from mq164_inputs import transfer, mirror

PANELS = ("mirror", "transfer")


def direct_transfer(root, rows, prior, revisions):
    """Rewind MQ150's transfer stream to the MQ60 jobs, including the gray frame."""
    src = run(root, "60_transfer")
    original = src/"pose/jobs.json"
    views = load(src/"blind/views.json", VIEWS[1])
    jobs, links = load(original), load(src/"pose/map.json", MAP[1])
    pins = load(src/"score/seal.json", SEALS[2])["captures"]
    plain = []
    for i, (r, link) in enumerate(zip(views, links, strict=True)):
        j = link["direct"]
        require(jobs[j] == dict(r, i=i, points=[]) and r["sha"] == prior["sha"][i]
                and r["name"] == prior["group"][i], "transfer direct image and person")
        plain.append(j)
    require(len(set(plain)) == 242, "transfer coverage")
    for row in rows:
        job, flip = links[row["i"]]["action"]
        require(jobs[job] == row["im"] and 1-2*flip == row["h"], "transfer candidate")
    for j, m in enumerate(MODELS):
        z, _, version = capture(run(root, "60_"+m+"_train")/"run", pins[m], m, original, len(jobs))
        require(version == revisions[m], "transfer revision")
        same(order(z[plain, :2], True), prior["raw"][:, j])
        same(sign(prior["raw"][:, j].mean(1)), prior["D"][:, j])
    return prior["raw"]


def direct_mirror(root, meta, fields):
    p = run(root, "61_route")/"input"
    require(load(p/"seal.json", PRIOR)["files"]["target.npz"] == digest(p/"target.npz"),
            "choice stream")
    data = array(p/"target.npz")
    same(data["ids"], fields["ids"])
    public, info, fold, _ = plan(run(root, "16_body"))
    idx = data["ids"]
    src = np.array([info[i]["group"] for i in idx])
    topic = [(public[i]["question"], tuple(public[i]["options"])) for i in idx]
    same(np.unique([x[0] for x in topic], return_inverse=True)[1], meta["block"])
    require(len(set(zip(meta["block"], fold[idx]))) == len(set(topic)), "fold leakage")
    return np.stack([order(data[m+"_choice"], True) for m in MODELS], axis=1), src


def validate_prompts(rows, old, new):
    require(len(rows) == len(old) == len(new) == 312, "pilot exclusion")
    for index, (r, v, w) in enumerate(zip(rows, old, new), start=4):
        for rec in (v, w):
            require((rec["index"], rec["i"], rec["panel"]) == (index, r["i"], r["panel"]),
                    "prompt identity")
        same(v["arms"]["N"]["scores"], w["arms"]["N"]["scores"])
        label = (r["specs"][0][1] if r["panel"] == "mirror" else
                 "Which hand of the person in the gray box is holding the " +
                 r["im"]["name"].replace("_", " ")+"?"+SUFFIX)
        pp = [prompts(label, r["h"], r["im"]["sha"], j) for j in (0, 1)]
        def stamp(t):
            return sha256(t.encode()).hexdigest()
        for k in ("E", "X", "L", "N"):
            same([stamp(p[k]) for p in pp], [z[1] for z in r["stamps"][k]])
            same([z[0] for z in r["stamps"][k]], [z[0] for z in r["stamps"]["L"]])
        desc, alpha = texts(label, [p["N"] for p in pp])
        bit = sha256(("MQ84"+r["im"]["sha"]).encode()).digest()[-1] % 2
        require(w["alpha"] == alpha == 2*bit-1 and desc["R"] == desc["N"][::-1], "alias")
        for k in ("N", "R"):
            same(w["prompts"][k], [stamp(t) for t in desc[k]])


def bind(root, teacher):
    early = run(root, "83_mapping")/"blind"
    versions = seal(early, BLIND)["versions"]
    first, second = run(root, "84_timing"), run(root, "85_rename")
    seal(first/"data", DATA)
    rows = load(first/"data/views.json")[4:]
    for src, pin in ((first, PREVIOUS), (second, HISTORY)):
        require(seal(src/"blind", pin)["data"] == DATA, "view manifest")
    logs = {}
    for m in MODELS:
        cfg = settings(teacher, m)
        require(cfg["revision"] == versions[m], "teacher")
        for src in (first, second):
            cap = Path((src/"capture.path").read_text().strip())
            require(cap.resolve().parent == src.resolve(), "capture owner")
            seal(cap/m, load(src/"blind/cost.json")[m]["seal"])
            current = load(cap/m/"config.json")
            for field in ("revision", "model", "seed", "ids", "pixels", "dtype"):
                require(current[field] == cfg[field], "capture "+field)
        old, new = history(first, m)[4:], read(cap/m/"scores.jsonl")
        validate_prompts(rows, old, new)
        logs[m] = old, new
    for panel in PANELS:
        keep = [i for i, r in enumerate(rows) if r["panel"] == panel]
        sub = [rows[i] for i in keep]
        meta = array(early/(panel+".npz"))
        ix = np.flatnonzero(meta["state"] == 3)
        h = meta["hand"][ix]
        same(ix, [r["i"] for r in sub])
        same(h, [r["h"] for r in sub])
        if panel == "mirror":
            fields, _ = mirror(root, teacher, meta, sub)
            direct, source = direct_mirror(root, meta, fields)
        else:
            fields, prior = transfer(root, meta, sub)
            direct = direct_transfer(root, sub, prior, versions)
            source = fields["sha"]
        n = len(source)
        require(n == len(set(fields["sha"])) == len(set(source)), "source reuse")
        same(fields["sha"][ix], [r["im"]["sha"] for r in sub])
        for j, m in enumerate(MODELS):
            ref = array(second/"blind"/(panel+"_"+m+".npz"))
            same(ref["rows"], ix)
            same(ref["h"], h)
            same(ref["direct"], sign(direct[:, j].mean(1)))
            same(ref["direct"], array(early/(panel+"_"+m+".npz"))["direct"])
            old, new = logs[m]
            a = np.array([new[i]["alpha"] for i in keep])
            same(ref["alpha"], a)
            raw = {}
            for k in ("L", "E", "X", "N", "R"):
                items = old if k in ("L", "E", "X") else new
                z = np.array([items[i]["arms"][k]["scores"] for i in keep], float)
                same(sign(order(z).mean(1))*h, ref[k][ix])
                raw[k] = z
            if panel == "transfer":
                same(prior["X"][:, j], ref["L"])
                same(prior["marked"][ix, j], order(raw["L"])*h[:, None])
            yield panel, m, ref, dict(ix=ix, h=h, a=a, d=direct[ix, j], topic=meta["block"][ix],
                                     source=source[ix], cluster=meta["group"][ix],
                                     sha=fields["sha"], state=meta["state"], **raw)
