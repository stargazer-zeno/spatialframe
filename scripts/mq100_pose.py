"""Fit, seal and score the MQ100 one-step visual agent on training archives.

python -B scripts/mq100_pose.py fit H60 I61 J83 T84 Q4_CAPTURE Q8_CAPTURE MQ91 NEW
python -B scripts/mq100_pose.py score MQ16 NEW SEAL_SHA OUT.json
The first command never opens MirrorQA answers. Keep the NEW directory private.
"""
from pathlib import Path
import sys

import numpy as np

from mq8_data import DATA, digest, dump, read
from mq30_data import plan, components, decode
from mq61_score import array
from mq77_inputs import MODELS, MAP, VIEWS, SEALS, capture, seal, binary, load
from mq83_predict import PRIOR
from mq83_score import BLIND
from mq91_check import verify_seals
from mq99_design import PREV, RAW
import mq100_policy as policy
from mq100_policy import check, vote, schedule, STARTS, RULES, SEED

PLAN = "f8bb62f5f1ccb2b448d700f1b86a80fdbe372696b60f3d763dca597a5b660177"
FROZEN = "dca91e43e2a889d8b2aed704c97439d8bde128bedfc410e092034585893ad8d2"
PROTOCOL = Path(__file__).resolve().parents[1]/"reports/mq100_pose/protocol.md"


def pins():
    check(digest(PROTOCOL) == PLAN, "protocol")
    return dict(plan=PLAN, policy=digest(Path(policy.__file__)), reader=digest(Path(__file__)))


def pair_vote(z):
    check(z.shape[1:] == (2, 10) and np.isfinite(z).all(), "direct responses")
    return vote(((z[:, 0, 1]-z[:, 0, 0])-(z[:, 1, 1]-z[:, 1, 0]))/2)


def qwen(panel, k, logits, state, j, t):
    outcome = array(t/"blind"/f"{panel}_{k}.npz")
    direct = pair_vote(logits)
    pose = outcome["E"]
    branch = np.where(state == 3, 2, (abs(state) == 1).astype(int))
    check(np.array_equal(direct, outcome["direct"]) and
          np.array_equal(direct, array(j/"blind"/f"{panel}_{k}.npz")["direct"]) and
          np.array_equal(outcome["rows"], np.flatnonzero(branch == 2)) and
          np.array_equal(pose[branch == 1], state[branch == 1]) and
          np.array_equal(pose[branch == 0], direct[branch == 0]), "sealed E and direct alignment")
    return logits, pose, branch


def hico(h, j, t, captures, versions):
    score = seal(h/"score", SEALS[2])
    saved = load(h/"score/records.json")
    photos = load(h/"blind/views.json", VIEWS[1])
    links = load(h/"pose/map.json", MAP[1])
    jobs = load(h/"pose/jobs.json")
    meta = array(j/"blind/transfer.npz")
    sha = [r["sha"] for r in photos]
    check(len(links) == len(photos) == len(set(sha)) == 242 and
          [r["name"] for r in photos] == meta["group"].tolist(), "HICO rows")
    ids = [link["direct"] for link in links]
    for i, pos in enumerate(ids):
        job = jobs[pos]
        check(job["i"] == i and not job["points"] and job["sha"] == sha[i], "HICO index")
    data, truth = {}, []
    for k, folder in zip(MODELS, captures, strict=True):
        raw, _, rev = capture(folder, score["captures"][k], k, h/"pose/jobs.json", len(jobs))
        check(versions[k] == rev, "model versions")
        data[k] = qwen("transfer", k, raw[ids, :2], meta["state"], j, t)
        records = saved[k]
        np.testing.assert_array_equal(pair_vote(data[k][0]), binary([r["pred"]["D"] for r in records]))
        truth.append(binary([r["y"] for r in records]))
    np.testing.assert_array_equal(*truth)
    return data, sha, truth[0]


def mirror(i, j, t, b, train_sha):
    seal(i/"input", PRIOR)
    audit = load(i/"input/audit.json")
    check(audit["shared_files"] == audit["shared_rgb"] == 0, "previous overlap")
    old = array(i/"input/target.npz")
    meta = array(j/"blind/mirror.npz")
    np.testing.assert_array_equal(old["cluster"], meta["group"])
    np.testing.assert_array_equal(old["state"], meta["state"])
    data = {k:qwen("mirror", k, old[k+"_choice"], old["state"], j, t) for k in MODELS}
    cap = Path((b/"train.path").read_text().strip())/"data"
    check(digest(cap/"seal.json") == RAW and digest(b/"decode/seal.json") == PREV, "InternVL")
    verify_seals(b/"inputs", cap, b/"decode")
    rows = load(b/"inputs/rows.json")
    records = load(b/"decode/decisions.json")
    ledger = {}
    for pos, (r, raw, v) in enumerate(zip(rows, read(cap/"raw.jsonl"), records, strict=True)):
        check(pos == raw["j"] and r["i"] == raw["i"] == v["i"] and raw["keys"][:2] == ["D"]*2,
              "InternVL order")
        if r["part"] == "hand":
            ledger[r["i"]] = (r["photo"]["sha"], raw["logits"][:2], v["pred"]["D"],
                              v["pred"]["EQ"], 2*int(bool(r["xy"])))
    ids = old["ids"]
    check(len(set(ids)) == len(ids) == len(ledger) == 240 and set(ids) == set(ledger), "same hands")
    sha, z, direct, pose, kind = zip(*(ledger[x] for x in ids))
    check(set(sha).isdisjoint(train_sha) and len(set(old["cluster"])) == 199, "sources")
    np.testing.assert_array_equal(pair_vote(np.array(z)), direct)
    np.testing.assert_array_equal(np.array(kind) == 2, old["state"] == 3)
    data["iv"] = np.array(z), np.array(pose), np.array(kind)
    return data, sha, ids, old["cluster"]


def decisions(data, sha, model):
    order = np.array([int(s[-1], 16)//2 % 2 for s in sha])
    result = {}
    for k, (z, request, state) in data.items():
        result[k] = dict(request=request, state=state, direct=pair_vote(z))
        for name, first in zip(STARTS, (order, order*0, order*0+1)):
            routes = schedule(z, first, model)
            result[k].update({name+"_"+key:value for key, value in routes.items()})
    return result


def train(h, i, j, t, f, g, b, out):
    src = pins()
    versions = seal(j/"blind", BLIND)["versions"]
    seal(t/"blind", FROZEN)
    source, keys, y = hico(h, j, t, (f, g), versions)
    model = policy.fit({k:(z, p) for k, (z, p, _) in source.items()}, y)
    dst, sha, ids, groups = mirror(i, j, t, b, keys)
    out.mkdir()
    dump(out/"model.json", model)
    for k, d in decisions(source, keys, model).items():
        np.savez(out/f"train_{k}.npz", **d, y=y, group=array(j/"blind/transfer.npz")["group"])
    for k, d in decisions(dst, sha, model).items():
        np.savez(out/f"mirror_{k}.npz", **d, ids=ids, sha=np.asarray(sha), group=groups)
    check(pins() == src, "source changed")
    dump(out/"seal.json", dict(source=src, versions=versions, inputs=[SEALS[2], PRIOR, BLIND,
         FROZEN, PREV, RAW], files={p.name:digest(p) for p in sorted(out.iterdir())}))
    print("RQ locked", digest(out/"seal.json"), "HICO", len(y), "MirrorQA", len(ids),
          "max_grad", {k:v["max_grad"] for k, v in model["heads"].items()})


def report(d, y):
    check(len(y) == len(d["group"]), "group size")
    return {s:policy.evaluate({k:d[s+"_"+k] for k in (*RULES, "stop")}, d["state"], d["request"],
                              d["direct"], y, d["group"]) for s in STARTS}


def score(base, out, pin, dest):
    meta = seal(out, pin)
    check(meta["source"] == pins() and not dest.exists(), "sealed inputs")
    data = {k:array(out/f"mirror_{k}.npz") for k in (*MODELS, "iv")}
    public, idx, _, parts = plan(base)
    ids = data["q4"]["ids"]
    check(len(ids) == len(set(ids)) == 240 and (parts[ids] == "hand").all(), "hand only")
    groups = components(public, idx)[ids]
    for d in data.values():
        np.testing.assert_array_equal(ids, d["ids"])
        np.testing.assert_array_equal(d["sha"], [public[n]["sha"] for n in ids])
        np.testing.assert_array_equal(groups, d["group"])
    path = DATA/"train_gold.jsonl"
    check(digest(path) == load(DATA/"manifest.json")["outputs"][path.name], "training answers")
    keys = [idx[n]["id"] for n in ids]
    with path.open("rb") as stream:
        gold = decode(stream, set(keys))
    y = np.array([gold[k] for k in keys])
    mirror_results = {k:report(v, y) for k, v in data.items()}
    history = {}
    for k in MODELS:
        train_data = array(out/f"train_{k}.npz")
        history[k] = report(train_data, train_data["y"])
    for panel, checks in ((history, [(159,193), (129,177)]),
                          (mirror_results, [(190,213), (152,213), (145,191)])):
        for k, (direct, pose) in zip(panel, checks, strict=True):
            for z in panel[k].values():
                check((z["direct_two"], z["full_E"]["correct"]) == (direct, pose), "historical anchor")
    gate = policy.gate(mirror_results)
    dump(dest, dict(plan=PLAN, decisions=pin, seed=SEED, draws=10000, gate=gate,
                    source_in_sample=history, mirror=mirror_results))
    print("gate", gate)
    for k, v in mirror_results.items():
        a = v["hash"]
        print(k, "stop", a["stop"], "oracle", a["oracle"], "correct",
              {name:r["correct"] for name, r in a["policies"].items()})


if __name__ == "__main__":
    mode, *args = sys.argv[1:]
    if mode == "fit":
        train(*map(Path, args))
    elif mode == "score":
        a, b, pin, dest = args
        score(Path(a), Path(b), pin, Path(dest))
    else:
        raise SystemExit(__doc__)
