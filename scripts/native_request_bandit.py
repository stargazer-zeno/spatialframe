"""Train and replay a two-action pre-tool contextual bandit on frozen train/dev caches.

Run with an unused NAS run directory. Saves three policies per SFT seed, blind
development traces, and source-paired scores. No official test input is opened.
"""
from pathlib import Path
import sys

import numpy as np
import torch


def expit(logits):
    return np.exp(-np.logaddexp(0., -logits))

import run_native_joint_evidence as joint
from eval_native_gain_gate import immutable, labels
from mirrorframe.native_gain_gate import Policy, rotations, public_raw_choice
from native_chain_scores import SEEDS, check, load, sha
from native_semantic_evidence import compatible, text_body
from report_semantic_gain import _bootstrap

PARENT = Path("artifacts/runs/native_joint_evidence_20261124T175017Z_pengxingchen-91")
METHODS = ("RL", "RL_cost", "CE")
COST = 0.02
KL = 0.015
L2 = 0.0015


def features(raw, prior_request, item):
    # All fields are known before observation. Never pass geometry or tool output here.
    four = float(len(item["options"]) == 4)
    human = float(item["category"] == "human")
    limb = float(compatible(item))
    base = np.array([1., *raw.features])
    return np.concatenate([base * scale for scale in (1., float(prior_request), four, human, limb)])


def fit(x, prior, gains, method):
    # Exact Bernoulli expected outcome gradient, using both real cached action outcomes.
    offset = np.where(prior, 1., -1.)
    delta = gains - (COST if method == "RL_cost" else 0.)
    def objective(w):
        change = x @ w
        z = offset + change
        p = expit(z)
        lognormal = np.logaddexp(0., z)
        kl = p * change - lognormal + np.logaddexp(0., offset)
        value = KL * kl
        grad = KL * change * p * (1-p)
        if method == "CE":
            active = gains != 0
            y = gains > 0
            value = value + active * (lognormal - y*z)
            grad = grad + active * (p-y)
        else:
            value = value - p*delta
            grad = grad - p*(1-p)*delta
        return value.mean()+L2*(w@w)/2, x.T@grad/len(x)+L2*w
    weights = torch.zeros(x.shape[1], dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.LBFGS([weights], max_iter=400, line_search_fn="strong_wolfe", tolerance_change=1e-12)
    def closure():
        value, gradient = objective(weights.detach().numpy())
        weights.grad = torch.from_numpy(gradient.copy())
        return torch.tensor(value, dtype=torch.float64)
    optimizer.step(closure)
    solution = weights.detach().numpy()
    check(np.isfinite(solution).all() and np.linalg.norm(objective(solution)[1]) < 0.0001, "Fit failed")
    return solution


def dispatch(weights, x, prior_request, direct_answer, fetch_answer):
    """Deploy on public pre-call features. The callback is invoked once only for CALL."""
    probability = float(expit((1. if prior_request else -1.) + np.dot(x, weights)))
    request = probability > 0.5
    answer = fetch_answer() if request else direct_answer
    return dict(request=request, probability=probability, answer=int(answer))


def data(split, seed, items):
    loc = PARENT / str(seed)
    path = loc / ("train_features.json" if split == "train" else "dev_predictions.json")
    report = Path("reports/native_joint_evidence_v1")
    expected = (load(report/str(seed)/"chain_freeze.json")["train_features"] if split == "train"
                else load(report/"blind_freeze.json")["predictions"][str(seed)])
    check(sha(path)==expected, "Parent trace hash mismatch")
    parent = load(path)
    policy = Policy.from_dict(load(joint.OLD/str(seed)/"policy.json"))
    scores = joint.score_rows(joint.OLD, split, items, seed)
    states = []
    for item, r, values in zip(items, parent, scores, strict=True):
        raw = rotations([v["direct"] for v in values])
        texts = [text_body(o) for o in item["options"]]
        direct = public_raw_choice(raw, texts)
        pre = policy.pre is not None and policy.post is not None and raw.pred >= 0 and policy.pre.probability(raw.features) > .5
        prior = bool(pre or compatible(item) or joint.joint.eligible(item))
        check(item["id"] == r["id"] and direct == r["direct"] and prior == r["request"], "Parent replay")
        # Reuse the exact enhanced reader on old calls. For newly reachable calls use
        # cyclic marked-view scores, returning the same direct answer on failure.
        ask = r["agent"] if prior else direct
        if not prior and item["observation"]:
            observed = rotations([v["marked"] for v in values])
            ask = public_raw_choice(observed, texts)
        check(prior or r["agent"] == direct, "Skip has hidden tool dependence")
        states.append((features(raw, prior, item), prior, direct, ask))
    return states


def targets(split, items):
    refs = labels(split, {i["id"]:len(i["options"]) for i in items})
    return np.array(["ABCD".index(refs[i["id"]]["answer"]) for i in items])


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    immutable(out/"protocol.json", dict(code=sha(__file__),seeds=SEEDS,kl=KL,l2=L2,call_cost_secondary=COST,
              primary="RL expected correctness vs frozen enhanced Agent; all 556 development questions",
              controls=["unchanged prior","CE on decisive training actions","always request","always skip"],
              threshold=.5,official_test=False,training=2247,reader="frozen parent on old requests, cyclic marked on new"))
    train, dev = (joint.public_rows(joint.OLD, split) for split in ("train","dev"))
    check(not {i["source_group"] for i in train} & {i["source_group"] for i in dev}, "Source overlap")
    yt = targets("train", train)
    for seed in SEEDS:
        print(f"{seed} train", flush=True)
        states = data("train", seed, train)
        xs, prior, direct, ask = map(np.array,zip(*states))
        gain = (ask == yt).astype(int) - (direct == yt).astype(int)
        ws = {m:fit(xs, prior, gain, m).tolist() for m in METHODS}
        immutable(out/f"policy_{seed}.json",dict(weights=ws,helpful=int(sum(gain>0)),harmful=int(sum(gain<0))))
        print(f"{seed} dev blind", flush=True)
        ws = load(out/f"policy_{seed}.json")["weights"]
        rows = []
        for item,(x,p,d,a) in zip(dev,data("dev",seed,dev),strict=True):
            row = dict(id=item["id"], prior=p, direct=d, forced=a, parent=a if p else d, available=bool(item["observation"]))
            for method,w in ws.items():
                reads = []
                def fetch():
                    check(sha(item["tool_record"])==item["tool_record_sha256"],"Cached tool identity")
                    reads.append(item["id"])
                    return a
                result = dispatch(w,x,p,d,fetch)
                check(len(reads)==int(result["request"]), "Unexpected read count")
                row[method] = dict(result,cache_reads=len(reads))
            rows.append(row)
        immutable(out/f"blind_{seed}.json",rows)
    immutable(out/"seal.json",{s:sha(out/f"blind_{s}.json") for s in SEEDS})
    y = targets("dev",dev)
    summary, deltas = {}, {}
    for seed in SEEDS:
        rows=load(out/f"blind_{seed}.json")
        old=np.array([r["parent"] for r in rows])==y
        prior=np.array([r["prior"] for r in rows])
        table=dict(parent_correct=int(old.sum()),parent_requests=int(prior.sum()),
                   direct_correct=int(sum(r["direct"]==a for r,a in zip(rows,y))),
                   always_call_correct=int(sum(r["forced"]==a for r,a in zip(rows,y))))
        for m in METHODS:
            asked=np.array([r[m]["request"] for r in rows])
            hits=np.array([r[m]["answer"] for r in rows])==y
            diff=hits.astype(int)-old.astype(int)
            deltas.setdefault(m,[]).append(diff)
            table[m]=dict(correct=int(hits.sum()),requests=int(asked.sum()),added=int(sum(asked & ~prior)),
                          skipped=int(sum(~asked & prior)),fixed=int(sum(diff>0)),harmed=int(sum(diff<0)),
                          failed_mark=int(sum(a and not r["available"] for a,r in zip(asked,rows))))
        summary[seed]=table
    deltas["RL-CE"] = np.array(deltas["RL"])-np.array(deltas["CE"])
    immutable(out/"metrics.json",dict(seeds=summary,paired=_bootstrap(dev,{m:np.mean(ds,axis=0) for m,ds in deltas.items()})))


if __name__=="__main__":
    run(Path(sys.argv[1]))
