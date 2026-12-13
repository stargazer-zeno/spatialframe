"""Independently verify sealed R1 vectors, full benchmark scores and cluster CIs.

Usage: PYTHONPATH=src:scripts python scripts/v2_r1_recount.py RUN. Verify the
blind seal before opening labels. Incomplete coverage yields a blind-only receipt.
"""
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SEEDS = ("20261125","20261126","20261127")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def validate(path, expected):
    if digest(path) != expected:
        raise ValueError(f"Changed source: {path}")


def datasets(protocol):
    """Reconstruct units from original benchmark annotations on their native option axes."""
    result = defaultdict(list)
    gold = ROOT/"data/annotations/native_official_v3"
    for split, prefix in (("dev","val"),("test","test")):
        path = gold/(prefix+"_gold.jsonl")
        validate(path,read(gold/"manifest.json")["outputs"][path.name])
        public = Path(read(ROOT/"reports/paper_p4_scale_9b/audit.json")["public_assets"][split]["geometry_file"])
        groups = {r["id"]:r["source_group"] for r in read(public)}
        for line in path.read_bytes().splitlines():
            r = json.loads(line)
            result[split].append((groups[r["id"]],{r["id"]:"ABCD".index(r["answer"])}))

    source = ROOT/"reports/v2_r0_readiness"
    validate(source/"seal.json","65d88345b502ed724d2774f4d80fc1efb71cdc0c313a5bb3b773ba59c17c188a")
    answers = {}
    for field in ("body","screen","pairs"):
        path = source/("p5_cross_consensus_"+field+".json")
        validate(path,read(source/"seal.json")[path.name])
        for row in read(path)["records"]:
            group = row["source_group"]
            if field != "pairs":
                selected, = [i for i,o in enumerate(row["options"]) if o.casefold().strip()==row["answer"]]
                answers[row["id"]] = selected
                result["consensus/"+field].append((group,{row["id"]:selected}))
            else:
                b,s = row["body_id"], row["screen_id"]
                same = row["body_answer"].split()[0] == row["screen_answer"]
                for name,keys in (("body",[b]),("screen",[s]),("both",[b,s]),
                                  ("same" if same else "opposite",[b,s])):
                    result["consensus/pairs/"+name].append((group,{k:answers[k] for k in keys}))
    pre = Path(protocol["upstream"]["p5"]).parent/"p5_final_preflight_20261209T150306Z_pengxingchen-91"
    validate(pre/"audit.json","3968f0faa06153a7f48800782debab38e3041fa84dc2b865835b5b3b77b60feb")
    audit = read(pre/"audit.json")
    path = pre/"metadata_group_proposal.json"
    validate(path,audit["proposal_sha256"])
    groups = {r["key"]:r["proposed_cluster"] for r in read(path)}
    labels = ROOT/"reports/paper_p5_gemini_only/pairs.json"
    validate(labels,audit["source_pairs"])
    for row in read(labels):
        pair = {}
        for frame in ("body","screen"):
            r = row[frame]
            item = {r["id"]:ord(r["choice"])-65}
            result["P5-312/"+frame].append((groups[row["pair_id"]],item))
            pair.update(item)
        result["P5-312/both"].append((groups[row["pair_id"]],pair))
    required = {"dev":556,"test":1107,"consensus/body":174,"consensus/screen":283,
                "consensus/pairs/same":73,"consensus/pairs/opposite":48}
    for name, rows in result.items():
        n = required.get(name,312 if name.startswith("P5-312") else 121)
        if len(rows)!=n or len({tuple(keys) for _,keys in rows})!=n:
            raise ValueError("Benchmark cardinality")
    return result


def verify_section(units, pack, section):
    groups = sorted({g for g,_ in units})
    ix = {g:i for i,g in enumerate(groups)}
    weight = np.random.default_rng(20260920).multinomial(len(groups),[1/len(groups)]*len(groups),size=2000)
    which = np.array([ix[g] for g,_ in units])
    denominator = weight.dot(np.bincount(which))
    def interval(values):
        totals = np.zeros(len(groups))
        np.add.at(totals,which,values.sum(0))
        samples = weight.dot(totals)*100/(3*denominator)
        return np.percentile(samples,[2.5,97.5])
    if section["n"]!=len(units) or section["groups"]!=len(groups):
        raise ValueError("Count or group mismatch")
    for mode in ("Vanilla","Circular"):
        scores = {}
        arms = set(pack[0][next(iter(units[0][1]))])
        if set(section[mode]["arms"])!=arms:
            raise ValueError("Missing arm")
        for arm in arms:
            hits = []
            for bank in pack:
                seed_hits = []
                for _,members in units:
                    ok = True
                    for key,correct in members.items():
                        vector = bank[key][arm]
                        ok &= vector[0]==correct if mode=="Vanilla" else set(vector)=={correct}
                    seed_hits.append(int(ok))
                hits.append(seed_hits)
            arr = scores[arm] = np.asarray(hits)
            ref = section[mode]["arms"][arm]
            if list(arr.sum(1))!=ref["correct"] or abs(arr.mean()-ref["accuracy"])>1e-12:
                raise ValueError("Integer recount mismatch")
            np.testing.assert_allclose(interval(arr),ref["ci95_pct"],rtol=0,atol=1e-8)
        pairs = {(a,b) for a in ("Init","FrameGuard-R1") for b in ("SFT-Cyclic","R-Marked","Init","Gemini Direct") if a!=b and b in arms}
        pairs.update((a+" R1",a) for a in ("Balanced-Pareto","High-Accuracy") if a in arms)
        if {a+" minus "+b for a,b in pairs}!=set(section[mode]["paired"]):
            raise ValueError("Missing paired contrasts")
        for a,b in pairs:
            d = scores[a]-scores[b]
            ref = section[mode]["paired"][a+" minus "+b]
            if list((d==1).sum(1))!=ref["fixed"] or list((d==-1).sum(1))!=ref["harmed"]:
                raise ValueError("Paired transition mismatch")
            np.testing.assert_allclose([100*d.mean(),*interval(d)],[ref["delta_pp"],*ref["ci95_pp"]],rtol=0,atol=1e-8)


def recount(run):
    path = run/"blind/seal.json"
    seal = read(path)
    validate(run/"protocol.json",seal["protocol"])
    protocol = read(run/"protocol.json")
    for name,value in seal["files"].items():
        validate(run/name,value)
    banks, identical = {}, Counter()
    for split,n in (("dev",556),("test",1107),("p5",624)):
        geometry = {r["id"]:r for r in read(run/"geometry"/(split+".json"))}
        if len(geometry)!=n:
            raise ValueError("Incomplete geometry")
        for size in ("4B","9B"):
            pack = []
            for seed in SEEDS:
                name = f"blind/{split}/{size}/{seed}.json"
                if name not in seal["files"]:
                    raise ValueError("Missing blind endpoint")
                rows = read(run/name)
                bank = {r["id"]:r["predictions"] for r in rows}
                if set(bank)!=set(geometry) or len(rows)!=n:
                    raise ValueError("Incomplete endpoint")
                for key,pred in bank.items():
                    decision = geometry[key]
                    base = pred["R-Marked"]
                    expected = base if decision["index"] is None else [decision["index"]]*len(base)
                    if expected!=pred["FrameGuard-R1"] or len(base) not in (2,4):
                        raise ValueError("Unexpected override")
                    if pred["FrameGuard-R1"]==pred["Init"]:
                        identical[f"{split}/{size}/{seed}"]+=1
                pack.append(bank)
            banks[split,size] = pack
    coverage = read(run/"coverage.json")
    final = Path(protocol["upstream"]["p5"])
    collection = final.parent/"p5_collection_20261209T005550Z_pengxingchen-91"
    validate(collection/"frozen_drafts.json",read(collection/"draft_seal.json")["sha256"])
    drafts = read(collection/"frozen_drafts.json")
    available = set(banks["p5","4B"][0])
    missing = set()
    families = Counter()
    for d in drafts:
        for frame in ("body","screen"):
            key = hashlib.sha256(f"{d['key']}|{frame}".encode()).hexdigest()[:24]
            if key not in available:
                missing.add(key)
            elif frame=="screen":
                families[d["family"]]+=1
    if sorted(missing)!=coverage["missing_ids"] or len(available)+len(missing)!=800:
        raise ValueError("Coverage disagreement")
    record = dict(blind_seal_sha256=digest(path), checked_vectors=6*(556+1107+624),
                  equal_to_init_all_rotations=identical, p5_available_screen_families=families,
                  missing_public_candidate_ids=len(missing))
    main = read(run/"metrics.json")
    if missing:
        if main["status"]!="blocked_before_grade" or main["scored_benchmarks"]!=0:
            raise ValueError("Graded before complete coverage")
        return dict(record,status="blind_recount_only",gold_opened=False,bootstrap_executed=False)
    units = datasets(protocol)
    if set(units)!=set(main["results"]):
        raise ValueError("Missing benchmark")
    for name,rows in units.items():
        for size in ("4B","9B"):
            verify_section(rows,banks[name if name in ("dev","test") else "p5",size],main["results"][name][size])
    return dict(record,status="all_counts_and_intervals_verified",benchmarks=len(units),bootstrap_draws=2000)


if __name__=="__main__":
    folder = Path(sys.argv[1])
    with (folder/"independent_recount.json").open("x") as out:
        json.dump(recount(folder),out,indent=2)
        out.write("\n")
