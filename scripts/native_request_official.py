"""Score the frozen local tool-request bandit and its matched control on the full official split.

Run from the checkout root with a new output directory. Read only original-view
features before selecting actions. Share real cached observations across policies,
seal all seed predictions, then open official answers for paired grading.
"""
from pathlib import Path
import sys

import numpy as np
import native_local_request_rl as local
import native_request_bandit as base
from native_semantic_evidence import observation
from native_chain_scores import rotations
from mirrorframe.io import read_jsonl

RUNS = Path("artifacts/runs")
TEST = RUNS / "native_warm_test_20261128T134824Z_pengxingchen-91"
TRAIN = RUNS / "request_local_rl_20261203T065045Z_pengxingchen-91"
GOLD = Path("data/annotations/native_official_v3/test_gold.jsonl")
ARMS = ("Agent", "RL", "CE")
check, load, sha, save = base.check, base.load, base.sha, base.immutable


def frozen_assets():
    hashes = {}
    for name in ("native_request_rl_v1", "native_fallback_language_v1"):
        for line in (Path("reports")/name/"assets.sha256").read_text().splitlines():
            digest, path = line.split(maxsplit=1)
            hashes[Path(path)] = digest
    return hashes


def score(seed, items, evidence, hashes, out):
    def checked(path):
        check(sha(path)==hashes[path],f"Asset mismatch: {path}")
        return load(path)

    checkpoint = checked(TRAIN/f"policy_{seed}.json")
    old = checked(TEST/f"pred_{seed}.json")
    policy_path = base.joint.OLD/str(seed)/"policy.json"
    baseline = base.Policy.from_dict(checked(policy_path))
    weight = old["adapter_sha256"]
    def view(item, mode):
        record = load(TEST/str(seed)/mode/(item["id"]+".json"))
        source = hashes[TEST/("inputs.json" if mode=="raw" else "items.json")]
        check((record["id"],record["weight"],record["source"])==(item["id"],weight,source),"Wrong score cache")
        values = record["scores"]
        n = len(item["options"])
        check(np.shape(values)==(n,n) and np.isfinite(values).all(),"Invalid score axes")
        return values

    states, raw_scores = [], []
    for item in items:
        raw = view(item,"raw")
        direct = base.rotations(raw)
        pred = base.public_raw_choice(direct,[base.text_body(o) for o in item["options"]])
        learned = baseline.pre is not None and baseline.post is not None and direct.pred>=0 and baseline.pre.probability(direct.features)>.5
        prior = bool(learned or base.compatible(item) or base.joint.joint.eligible(item))
        states.append((base.features(direct,prior,item),prior,pred))
        raw_scores.append(raw)

    bank_path = TRAIN/f"bank_{seed}.npz"
    check(sha(bank_path)==checkpoint["bank"]==hashes[bank_path],"Bank binding")
    groups = [i["source_group"] for i in items]
    prior = np.array([s[1] for s in states])
    probabilities = {}
    with np.load(bank_path) as bank:
        check(len(bank["groups"])==2247 and not set(groups)&set(bank["groups"]),"Train/test identity")
        nearest = local.neighbors(local.encode(items,states,checkpoint["vocab"]),bank["bank"],groups,bank["groups"])
        for arm in local.ARMS:
            cfg = checkpoint["arms"][arm]["best"]
            probabilities[arm] = local.probabilities(bank["gains"][nearest[:,:cfg["k"]]],prior,cfg["beta"],arm)

    rows = []
    for j,(item,state,ref) in enumerate(zip(items,states,old["rows"],strict=True)):
        _,prior_request,direct = state
        actions = {"Agent":prior_request, **{a:bool(probabilities[a][j]>.5) for a in local.ARMS}}
        observed_answer = None
        if any(actions.values()):
            observation(item)
            raw = raw_scores[j]
            marked = view(item,"marked") if item["observation"] else raw
            values = [dict(shift=s,original_slot=order,direct=raw[s],marked=marked[s])
                      for s,order,_ in rotations(item["options"])]
            q = base.joint.old.question(item,values)
            if prior_request:
                parent = base.joint.old.decisions([item],[q],baseline)[0]
                extra = evidence[item["id"]] if base.joint.joint.eligible(item) else None
                observed_answer = base.joint.joint.enhance(item,parent,values,extra)["agent"]
            else:
                observed_answer = q.marked_choice
        answers = {arm:int(observed_answer if ask else direct) for arm,ask in actions.items()}
        check(ref["id"]==item["id"] and answers["Agent"]==ref["parent"],"Frozen Agent replay mismatch")
        rows.append(dict(id=item["id"],category=item["category"],source_group=item["source_group"],direct=direct,
                         marked_available=bool(item["observation"]),tool_answer=observed_answer,
                         actions=actions,answers=answers,p_call={a:float(probabilities[a][j]) for a in local.ARMS}))
    save(out/f"pred_{seed}.json",rows)


def grade(out, items, hashes):
    seal = load(out/"seal.json")
    check(all(sha(out/f"pred_{s}.json")==seal[str(s)] for s in base.SEEDS),"Blind seal mismatch")
    check(sha(GOLD)==hashes[GOLD],"Gold hash mismatch")
    refs = read_jsonl(GOLD)
    gold = {r["id"]:"ABCD".index(r["answer"]) for r in refs}
    check(len(gold)==len(refs)==len(items)==1107 and set(gold)=={i["id"] for i in items},"Official IDs")
    y = np.array([gold[i["id"]] for i in items])
    counts, changes = {}, []
    deltas = {"RL-Agent":[], "CE-Agent":[], "RL-CE":[]}
    for s in base.SEEDS:
        rows = load(out/f"pred_{s}.json")
        check([r["id"] for r in rows]==[i["id"] for i in items],"Row order")
        hit = {a:np.array([r["answers"][a] for r in rows])==y for a in ARMS}
        asks = {a:np.array([r["actions"][a] for r in rows]) for a in ARMS}
        counts[s] = {}
        for arm in ARMS:
            delta = hit[arm].astype(int)-hit["Agent"].astype(int)
            changed = asks[arm]!=asks["Agent"]
            check(not any(delta[~changed]),"Unattributed answer change")
            counts[s][arm] = dict(correct=int(hit[arm].sum()), requests=int(asks[arm].sum()),
                    added=int(sum(asks[arm]&~asks["Agent"])), skipped=int(sum(~asks[arm]&asks["Agent"])),
                    fixed=int(sum(delta>0)),harmed=int(sum(delta<0)),
                    domains={c:sum(int(h) for h,r in zip(hit[arm],rows) if r["category"]==c) for c in ("human","animal")})
            if arm=="RL":
                for j in np.flatnonzero(changed):
                    changes.append(dict(seed=s,**rows[j],gold=int(y[j]),delta=int(delta[j])))
        for key in deltas:
            a,b=key.split("-")
            deltas[key].append(hit[a].astype(int)-hit[b].astype(int))
    save(out/"changes.json",changes)
    save(out/"metrics.json",dict(seeds=counts,paired=base._bootstrap(items,{k:np.mean(d,axis=0) for k,d in deltas.items()})))


def main(out):
    out.mkdir(parents=True,exist_ok=False)
    hashes = frozen_assets()
    for path in (TEST/"items.json",TEST/"inputs.json",TEST/"evidence.json",Path(local.__file__).resolve().relative_to(Path.cwd()),Path("scripts/native_request_bandit.py")):
        check(sha(path)==hashes[path],f"Input mismatch: {path}")
    items = load(TEST/"items.json")
    check(len(items)==len({i["id"] for i in items})==1107,"Official denominator")
    save(out/"protocol.json",dict(code=sha(__file__),seeds=base.SEEDS,n=len(items),primary="RL-Agent",
        controls=ARMS,threshold=.5,method=str(TRAIN),training_questions=2247,
        policy_hashes={s:hashes[TRAIN/f"policy_{s}.json"] for s in base.SEEDS},
        input_hash=hashes[TEST/"items.json"],evaluation="full official original options; frozen real tool replay"))
    ev = base.joint.joint.evidence_map(TEST/"evidence.json",items,"dev",hashes[TEST/"evidence.json"])
    for s in base.SEEDS:
        print(s,"predicting",flush=True)
        score(s,items,ev,hashes,out)
    save(out/"seal.json",{s:sha(out/f"pred_{s}.json") for s in base.SEEDS})
    grade(out,items,hashes)


if __name__=="__main__":
    main(Path(sys.argv[1]))
