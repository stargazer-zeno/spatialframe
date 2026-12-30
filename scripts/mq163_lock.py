"""Freeze MQ163 HICO decisions before joining historical training outcomes.

python -B scripts/mq163_lock.py RUNS NEW_DIR
Requires sealed MQ150, MQ161 and their upstream training archives.
"""
import argparse
from pathlib import Path
import numpy as np

from mq8_data import dump, digest
from mq61_score import array
from mq77_inputs import load, seal, MODELS
from mq77_policy import require, sign
from mq150_data import hico, run, same, SIZES
from mq150_run import versions
import mq163_policy as policy

PRIOR = "f2897913a6c5baba3c3b7cfc0c6f362be064a5628a4356717774f18dfcf47bbe"
OBS = "045e16b0f586251f60ce6209271af8d05fd981e1e6a8f4aa0e580a3ee84551bd"
REPORT = Path(__file__).resolve().parents[1]/"reports/mq163_conflict"


def signature():
    return {p.name: digest(p) for p in (REPORT/"protocol.md", Path(__file__), Path(policy.__file__))}


def routes(root, bank):
    earlier = run(root, "150_trust")/"fitted"
    require(seal(earlier, PRIOR)["version"] == versions(), "MQ150 versions")
    blind = run(root, "161_evidence")/"blind"
    seal(blind, OBS)
    ext = array(blind/"external.npz")
    records = load(run(root, "128_hico")/"selected/routes.json")
    start = 0
    for name, (n, _) in SIZES.items():
        z = bank[name]
        old = array(earlier/(name+".npz"))
        for k in ("sha", "group", "active", "clean", "A", "X", "D"):
            same(z[k], old[k])
        items = records[start:start+n]
        start += n
        same(z["sha"], [r["sha"] for r in items])
        same(z["group"], [r["name"] for r in items])
        state, h, slot = [np.array([r[k] for r in items]) for k in ("state", "h", "slot")]
        pair = state == 3
        single = abs(state) == 1
        same(z["active"], slot != 0)
        same(z["pair"], pair)
        same(abs(h), pair.astype(int))
        same(z["A"], np.where(slot[:, None], slot[:, None], z["X"]))
        same(z["X"][~pair], np.where(single[:, None], state[:, None], z["D"])[~pair])
        if name != "crossed":
            same(ext[name+"_pose"], h)
            for j, m in enumerate(MODELS):
                same(ext[name+"_"+m][pair], (h*z["X"][:, j])[pair])
        yield name, z, old, state, h
    require(start == len(records) == 422, "record count")


def panel(name, z, old, state, h, bias, stream):
    pair, active = z["pair"], z["active"]
    n = len(h)
    single = int(sum(abs(state) == 1))
    info = dict(n=n, groups=len(set(z["group"])), dual=int(sum(pair)), single=single,
                no_wrist_vote=int(sum((state == 0) | (state == 2))), active=int(sum(active)),
                clean=int(sum(z["clean"])), models={})
    meta = {k: z[k] for k in ("sha", "group", "active", "clean", "marked", "raw")}
    output = dict(**meta, h=h, state=state, bias=np.broadcast_to(bias, (n, 2)))
    votes = []
    for j, m in enumerate(MODELS):
        p, x = z["A"][:, j], z["X"][:, j]
        raw, marks = z["raw"][:, j], z["marked"][:, j]
        ans, pool, adjusted = policy.decide(p, active, x, raw, marks, bias[..., j], 2*stream+j)
        for k, hist in (("P", "A"), ("D", "D"), ("X", "X"), ("C", "C")):
            same(ans[k], old[hist][:, j])
        np.testing.assert_allclose(adjusted.mean(1), raw.mean(1), rtol=0, atol=1e-12)
        same(pool, p != old["C"][:, j])
        require(not np.any(pool & ~pair), "non-pair marked vote")
        count = {k: int(sum(a != ans["C"])) for k, a in ans.items()}
        pattern = {k: policy.preference(r) for k, r in
                   (("all", raw), ("pool", raw[pool]), ("calibrated", adjusted[pool]))}
        sign_product = sign(marks[pair]).prod(1)
        info["models"][m] = dict(letters=pattern, changes=count,
            marked_stable=int(sum(sign_product == 1)), marked_tie=int(sum(sign_product == 0)),
            conflict=int(sum(active & (p*x == -1))), pool=int(sum(pool)),
            pool_groups=len(set(z["group"][pool])),
            missing={k: int(sum(a == 0)) for k, a in ans.items() if (a == 0).any()},
            calls=policy.cost(n, single, int(sum(active)), int(sum(pool))),
            identical={k: [b for b in ("A", "C", "D", "X", "K", "G", "B", "I")
                           if np.array_equal(ans[k], old[b][:, j])] for k in policy.MAIN})
        votes.append(ans)
        print(name, m, "conflict", sum(pool), "choices", pattern["pool"],
              "restored", {k: count[k] for k in ("first", "second", "mean", "U", "B")})
    for k in policy.METHODS:
        output[k] = np.column_stack([v[k] for v in votes])
    return output, info


def lock(root, out):
    code = signature()
    bank = hico(root)
    src = bank["source"]
    fixed = policy.offsets(src["raw"], src["group"], False)
    held = policy.offsets(src["raw"], src["group"], True)
    report = dict(seed=policy.SEED, source_bias=fixed.tolist(), calibration_calls=2*len(src["sha"]),
                  models=list(MODELS), panels={})
    out.mkdir()
    for i, (name, z, old, state, h) in enumerate(routes(root, bank)):
        b = held if name == "source" else fixed
        a, report["panels"][name] = panel(name, z, old, state, h, b, i)
        np.savez(out/(name+".npz"), **a)
    dump(out/"coverage.json", report)
    require(code == signature(), "code drift")
    dump(out/"seal.json", dict(code=code, prior=PRIOR, observations=OBS,
                               files={p.name: digest(p) for p in out.iterdir()}))
    print("sealed", digest(out/"seal.json"))


def frozen(folder, pin):
    s = seal(folder, pin)
    require(s["code"] == signature() and s["prior"] == PRIOR and s["observations"] == OBS and
            set(s["files"]) == {k+".npz" for k in SIZES} | {"coverage.json"}, "inputs")
    return load(folder/"coverage.json")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("paths", nargs=2, type=Path)
    lock(*cli.parse_args().paths)
