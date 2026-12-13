"""Independently verify sealed R1 vectors, full benchmark scores and cluster CIs.

Usage: PYTHONPATH=src:scripts python scripts/v2_r1_recount.py RUN [METRICS OUTPUT]. Verify the
frozen inputs, reconstruct authorized units, and bind the receipt to the scored file.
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


def datasets(protocol, available):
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
    excluded = defaultdict(list)
    totals = Counter()
    for field in ("body","screen","pairs"):
        path = source/("p5_cross_consensus_"+field+".json")
        validate(path,read(source/"seal.json")[path.name])
        for row in read(path)["records"]:
            group = row["source_group"]
            if field != "pairs":
                name = "consensus_covered/"+field
                totals[name] += 1
                if row["id"] not in available:
                    excluded[name].append({"id":row["id"]})
                    continue
                selected, = [i for i,o in enumerate(row["options"]) if o.casefold().strip()==row["answer"]]
                answers[row["id"]] = selected
                result[name].append((group,{row["id"]:selected}))
            else:
                b,s = row["body_id"], row["screen_id"]
                same = row["body_answer"].split()[0] == row["screen_answer"]
                for name,keys in (("body",[b]),("screen",[s]),("both",[b,s]),
                                  ("same" if same else "opposite",[b,s])):
                    label = "consensus_covered/pairs/"+name
                    totals[label] += 1
                    if b in available and s in available:
                        result[label].append((group,{k:answers[k] for k in keys}))
                    else:
                        excluded[label].append(dict(body_id=b, screen_id=s))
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
        if row["family"] == "human2":
            side = "same" if len(set(pair.values())) == 1 else "opposite"
            result["P5-312/"+side].append((groups[row["pair_id"]],pair))
    required = {"dev":556, "test":1107, "P5-312/body":312, "P5-312/screen":312,
                "P5-312/both":312, "P5-312/same":52, "P5-312/opposite":137}
    expected = {"body":174,"screen":283,"pairs/body":121,"pairs/screen":121,
                "pairs/both":121,"pairs/same":73,"pairs/opposite":48}
    if totals != {"consensus_covered/"+k:v for k,v in expected.items()}:
        raise ValueError("R0 universe mismatch")
    coverage = {}
    for label,total in totals.items():
        required[label] = total-len(excluded[label])
        coverage[label] = dict(covered_n=required[label], missing_unforwarded_n=len(excluded[label]),
                               total_r0_n=total, missing_members=excluded[label])
    for name,n in required.items():
        rows = result[name]
        if len(rows)!=n or len({tuple(keys) for _,keys in rows})!=n:
            raise ValueError("Benchmark cardinality")
    if len({group for group,_ in result["P5-312/both"]}) != 233:
        raise ValueError("P6a cluster mismatch")
    return result, coverage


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


def recount(run, metrics):
    path = run/"blind/seal.json"
    validate(path,"539dc02c41e0a9b3d941bcbde7ce4b890a8604ea1e848fec87816a043811bf0f")
    seal = read(path)
    validate(run/"protocol.json",seal["protocol"])
    protocol = read(run/"protocol.json")
    validate(ROOT/"src/mirrorframe/frame_geometry_v2.py",protocol["parser_sha256"])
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
    main = read(metrics)
    units, projected = datasets(protocol, available)
    if (main["coverage"] != projected or main["missing_candidate_ids"] != sorted(missing)
            or main["parser_sha256"] != protocol["parser_sha256"] or main["blind_seal_sha256"] != digest(path)
            or main["seeds"] != list(SEEDS) or main["bootstrap_draws"] != 2000 or main["bootstrap_seed"] != 20260920):
        raise ValueError("Scoring provenance or coverage disagreement")
    if set(units)!=set(main["results"]):
        raise ValueError("Missing benchmark")
    for name,rows in units.items():
        for size in ("4B","9B"):
            verify_section(rows,banks[name if name in ("dev","test") else "p5",size],main["results"][name][size])
    return dict(record,status="all_counts_and_intervals_verified",benchmarks=len(units),bootstrap_draws=2000,
                bootstrap_seed=20260920, metrics_sha256=digest(metrics), gold_opened=True)


if __name__=="__main__":
    folder = Path(sys.argv[1])
    metrics, output = (map(Path,sys.argv[2:]) if len(sys.argv)>2 else
                       (folder/"metrics.json", folder/"independent_recount.json"))
    result = recount(folder, metrics)
    with output.open("x") as out:
        json.dump(result,out,indent=2)
        out.write("\n")
