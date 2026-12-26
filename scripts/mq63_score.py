"""Score MQ63 only after both prediction sets are sealed.

python -B scripts/mq63_score.py BASE MQ61 MQ62 ROOT
Writes aggregate results from private training-set decisions.
"""
import argparse
from pathlib import Path
import numpy as np

from mq8_data import dump, digest
from mq16_fit import require, load
from mq23_transfer import verify
from mq30_data import plan
from mq46_pairs import pairs
from mq61_audit import linked
from mq61_data import KEYS
from mq61_score import array, read, stats, effects
from mq63_views import PROTOCOL
import mq63_predict
from mq63_predict import POLICIES, PREVIOUS


def validate(root, direct):
    path = root/"predictions"
    s = load(path/"seal.json")
    require(s["protocol"] == digest(PROTOCOL) and s["code"] == digest(Path(mq63_predict.__file__))
            and s["previous"] == PREVIOUS and s["jobs"] == digest(root/"views/jobs.json")
            and set(s["captures"]) == set(KEYS), "provenance")
    verify(direct/"predictions", {"seal.json": PREVIOUS})
    verify(direct/"predictions", load(direct/"predictions/seal.json")["files"])
    verify(path, s["files"])
    jobs = load(root/"views/jobs.json")
    for k in KEYS:
        p, a = [array(path/(k+"_"+t+".npz")) for t in ("side", "action")]
        require(set(p) == set(POLICIES) and set(a) == set(p) | {"flip", "odd"} and
                all(v.shape == (240,) and np.isin(v, [-1, 0, 1]).all() for v in p.values()) and
                all(v.shape == (184,) and np.isfinite(v).all() for v in a.values()), "coverage")
        np.testing.assert_array_equal(a["flip"], [j["reflect"] for j in jobs])
        np.testing.assert_array_equal(a["odd"], [int(j["sha"][-1], 16) % 2 for j in jobs])


def rank(score, proxy):
    pos, neg = score[proxy == 1], score[proxy == -1]
    require(len(pos)*len(neg) and len(pos)+len(neg) == len(score), "binary proxy")
    delta = pos[:, None]-neg[None, :]
    return dict(auc=float((delta > 0).mean()+.5*(delta == 0).mean()), n=len(score),
                proxy_right=len(pos), choose_right=int(sum(score > 1e-12)))


def components(a):
    f, r, l, u, c = [a[k] for k in ("F", "R", "L", "U", "C")]
    color = (c-(f+r)/2)*np.where(a["odd"], -1, 1)
    values = dict(action=(f+r)/2, location=(f-r)/2, palette=color, view=(l-u)/2)
    return {k: dict(mean=float(x[a["flip"]].mean()), absolute=float(abs(x[a["flip"]]).mean()))
            for k, x in values.items()}


def gap(p, arm, y, groups, mask):
    return effects({("G" if k == arm else k): v for k, v in p.items()}, y, groups, mask)


def analyze(root, prior, direct, k, data, history, y, links):
    saved = root/"predictions"
    p = array(saved/(k+"_side.npz"))
    a = array(saved/(k+"_action.npz"))
    b = array(direct/"predictions"/(k+"_high.npz"))
    h, state, group = data["h"], data["state"], data["cluster"]
    pair = state == 3
    old = array(prior/"fit"/(k+"_target.npz"))["F"]
    p.update(old=np.where(pair, old, b["B"]), D=b["D"], B=b["B"], K=b["K"])
    active = np.zeros(len(y), bool)
    active[pair] = a["flip"]
    masks = dict(all=np.ones(len(y), bool), pair=pair, eligible=active, flagged=pair & ~active,
                 single=abs(state) == 1, rest=(h == 0) & (abs(state) != 1),
                 rare=h == 1, usual=h == -1, screen_left=y*h == -1, screen_right=y*h == 1,
                 body_left=y == -1, body_right=y == 1)
    counts = {s: stats(p, y, m) for s, m in masks.items()}
    gaps = {s: gap(p, "T", y, group, masks[s]) for s in ("all", "pair", "rare", "usual")}
    against = gap({k: p[k] for k in POLICIES}, "F", y, group, masks["all"])
    ranking = {s: {m: rank(a[m][masks[s][pair]], (y*h)[masks[s]]) for m in POLICIES}
               for s in ("pair", "rare", "usual", "eligible")}
    disagreement = {}
    for first, second in (("F", "R"), ("L", "U"), ("F", "T"), ("F", "E")):
        diff = active & (p[first] != p[second])
        disagreement[first+second] = stats({k: p[k] for k in POLICIES}, y, diff)
    hist = history[k+"_M"] == y[:, None]
    m = dict(per_variant=hist.sum(0).tolist(), mean=float(hist.sum(0).mean()),
             all=int(hist.all(1).sum()))
    budget = {k: 2*int(sum(abs(state) != 1)) for k in p}
    budget["E"] += 2*int(sum(active))
    budget["D"] = 2*len(y)
    return dict(counts=counts, gaps=gaps, baseline_minus=against, ranking=ranking,
                disagreement=disagreement, components=components(a), M=m, inputs=budget,
                same_text=linked(p, y, links))


def gate(record):
    c = record["counts"]
    n = {k: c["all"][k]["correct"] for k in POLICIES}
    return dict(interval=record["gaps"]["all"]["F"]["ci"][0] > 0,
                colors=min(n["L"], n["U"]) > n["F"],
                order=all(c[s]["T"]["correct"] >= c[s]["F"]["correct"] for s in ("rare", "usual")),
                mirror=n["T"] >= n["R"], historical=n["T"] >= record["M"]["mean"])


def run(base, prior, direct, root):
    validate(root, direct)
    _, test, hist, y = read(base, prior/"input", prior/"fit")
    public, idx = plan(base)[:2]
    links = pairs(*[[s[i] for i in test["ids"]] for s in (public, idx)], y)
    require((len(links["change"]), len(links["keep"])) == (14, 54), "links")
    result, checks = {}, {}
    for k in KEYS:
        v = analyze(root, prior, direct, k, test, hist, y, links)
        checks[k] = gate(v)
        result[k] = v
        print(k, {m: t["correct"] for m, t in v["counts"]["all"].items() if m != "n"})
        print(v["gaps"]["all"]["F"], checks[k])
    out = root/"score"
    out.mkdir()
    dump(out/"results.json", dict(models=result, gate=checks, advance=all(all(c.values()) for c in
         checks.values()), scope=load(root/"views/selection.json"), audit=load(root/"predictions/audit.json")))
    dump(out/"seal.json", dict(code=digest(Path(__file__)), results=digest(out/"results.json"),
         predictions=digest(root/"predictions/seal.json")))
    print(out/"results.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("base", "prior", "direct", "root"):
        parser.add_argument(k, type=Path)
    run(**vars(parser.parse_args()))
