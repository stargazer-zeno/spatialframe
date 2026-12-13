"""Seal FrameGuard CPU replay from frozen public receipts. Run with PYTHONPATH=src:scripts.

Run without arguments to create a fresh blind run. Existing endpoint vectors
are the audited readouts from physical cyclic logits, on the original option axis.
Use grade RUN OUTPUT to score the authorized denominators from the final seal.
"""
import hashlib
import json
import socket
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image
from mirrorframe import frame_geometry_v2 as geo

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT.parent / "ag-agent-paper-v1/artifacts/runs"
P1 = OLD / "p1_direct_20261207T142232Z_pengxingchen-91"
COL = OLD / "p5_collection_20261209T005550Z_pengxingchen-91"
PUBLIC = ROOT.parent / "native-joint-evidence-v1/artifacts/runs/interactive_grpo_20261205T091135Z_pengxingchen-91"
SEEDS = ("20261125", "20261126", "20261127")
REPORT = ROOT / "reports/v2_r1_dual_frame"


def load(path, expected=None):
    data = path.read_bytes()
    if expected is not None and hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Digest mismatch: {path}")
    return json.loads(data)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n").encode()
    with path.open("xb") as out:
        out.write(data)
    return hashlib.sha256(data).hexdigest()


def geometry(item, pose):
    frame = geo.parse_reference_frame(item["question"], item["options"])
    path = Path(item["tool_record"])
    receipt = load(path, item["tool_record_sha256"])
    if receipt["id"] != item["id"] or pose["image_sha256"] != item["image_sha256"]:
        raise ValueError("Unbound public evidence")
    obs = receipt["observation"]
    sources = {str(path): item["tool_record_sha256"]}
    if frame == geo.BODY:
        decision = geo.body_geometry(item, obs, pose)
    else:
        if hashlib.sha256(Path(item["image"]).read_bytes()).hexdigest() != item["image_sha256"]:
            raise ValueError("Image geometry identity mismatch")
        with Image.open(item["image"]) as im:
            size = im.size
        fields = ((obs.get("tool") or {}).get("observations") or {})
        target = geo.box(fields.get("target_box"), size)
        owner = geo.box(fields.get("subject_box") or fields.get("owner_box"), size)
        if target is None or frame == geo.RELATIVE and owner is None:
            folder = path.parents[1] / "items" / item["id"]
            norm = folder / "normalized_geometry.json"
            hashes = pose.get("target_record_hashes", {})
            pixel = folder / ("face_geometry.json" if item["route"]=="face_pixel_api" else "pixel_geometry.json")
            expected = hashes.get(str(pixel))
            if norm.exists():
                norm_hash = hashes.get(str(norm)) or hashlib.sha256(norm.read_bytes()).hexdigest()
                converted = load(norm, norm_hash)
                sources[str(norm)] = norm_hash
                face = "pixel_response_sha256" in converted
                pixel = folder / ("face_geometry.json" if face else "pixel_geometry.json")
                expected = converted["pixel_response_sha256" if face else "source_sha256"]
                if hashes.get(str(pixel), expected) != expected:
                    raise ValueError("Conflicting public geometry fingerprints")
            if pixel.exists():
                fingerprint = expected or hashlib.sha256(pixel.read_bytes()).hexdigest()
                raw = load(pixel, fingerprint)
                sources[str(pixel)] = fingerprint
                value = raw.get("value") or {}
                scale = value.get("image_size")
                transport = path.parents[1]/"transport_images"/(item["image_sha256"]+"_1600_3145728.json")
                actual_size = list(size)
                if transport.exists():
                    meta = load(transport)
                    if meta["source_sha256"] != item["image_sha256"] or meta["source_size"] != actual_size:
                        raise ValueError("Transport source identity mismatch")
                    encoded = transport.with_suffix(".jpg")
                    if hashlib.sha256(encoded.read_bytes()).hexdigest() != meta["transport_sha256"]:
                        raise ValueError("Transport image fingerprint mismatch")
                    with Image.open(encoded) as im:
                        actual_size = list(im.size)
                if (raw["status"] == value.get("status") == "ok" and value.get("coordinate_space") == "pixel"
                        and scale == actual_size):
                    target = target or geo.box(value.get("target_box"), scale)
                    owner = owner or geo.box(value.get("owner_box"), scale)
            target = target or geo.box(pose.get("target_box"), (1000, 1000))
        decision = geo.screen_geometry(frame, item["options"], target, owner)
    return dict(id=item["id"], frame=frame, receipt_sha256=sources, **decision)


def blind():
    run = ROOT / "artifacts/runs" / ("v2_r1_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_") + socket.gethostname())
    run.mkdir()
    print(run, flush=True)
    p4 = load(ROOT / "reports/paper_p4_scale_9b/audit.json")
    p5 = load(ROOT / "reports/paper_p5_final/audit.json")
    final = Path(p5["source_run"])
    p5seal = load(final / "blind/seal.json", p5["prediction_seal"])
    routes = load(COL / "method_freeze.json", p5["method"])["routes"]
    p1seal = load(ROOT / "reports/paper_p1_baselines/seal.json")
    protocol = dict(run=str(run), seeds=SEEDS, bootstrap_draws=2000, bootstrap_seed=20260920,
                    center_dead_zone=.04, relative_dead_zone=.08, model_forwards=0, external_calls=0,
                    label_provenance="Machine consensus on P5; no human verification",
                    parser_sha256=hashlib.sha256(Path(geo.__file__).read_bytes()).hexdigest(),
                    worker_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    upstream=dict(p1=str(P1), p4=p4["run"], p5=str(final)),
                    routes=routes, fallback="R-Marked, on each original rotation")
    folds = load(ROOT/"reports/v2_r0_readiness/train_5fold.json",
                 load(ROOT/"reports/v2_r0_readiness/seal.json")["train_5fold.json"])
    train = {i["id"]: i for i in load(PUBLIC/"train.json", p4["public_assets"]["train"]["public"])}
    calibration = [Counter() for _ in range(5)]
    for row in folds:
        item = train[row["id"]]
        calibration[row["fold"]][geo.parse_reference_frame(item["question"], item["options"])] += 1
    protocol["source_commit"] = "cc494e04996df893d17097813f78e5a0e4d59a20"
    protocol["training_fold_frames"] = calibration
    protocol["calibration"] = "Fixed physical thresholds by instruction; training-fold parser coverage only."
    protocol_hash = write(run / "protocol.json", protocol)
    files, counts = {}, {}
    for split in ("dev", "test", "p5"):
        if split == "p5":
            ev = load(final / "evidence_seal.json")
            if ev["rows"] != p5["evidence"]:
                raise ValueError("Unbound P5 geometry")
            binding = load(final / "view_binding.json")
            if binding["release"] != p5seal["release"] or binding["items"] != ev["inputs"]:
                raise ValueError("Changed P5 view binding")
            items = load(final / "items.json", ev["inputs"])
            evidence = load(final / "evidence.json", ev["rows"])
        else:
            asset = p4["public_assets"][split]
            items = load(PUBLIC / (split+".json"), asset["public"])
            evidence = load(Path(asset["geometry_file"]), asset["geometry_sha256"])
        poses = {r["id"]: r for r in evidence}
        if len(items) != {"dev":556,"test":1107,"p5":624}[split] or len({i["id"] for i in items}) != len(items):
            raise ValueError("Public denominator")
        with ThreadPoolExecutor(8) as pool:
            decisions = list(pool.map(lambda i: geometry(i, poses[i["id"]]), items))
        print(split, Counter(d["frame"] for d in decisions), flush=True)
        files[f"geometry/{split}.json"] = write(run / "geometry" / (split+".json"), decisions)
        counts[split] = dict(Counter(d["frame"] for d in decisions))
        for size in ("4B", "9B"):
            for seed in SEEDS:
                if split == "p5":
                    key = f"blind/{size}/{seed}.json"
                    rows = load(final/key, p5seal["files"][key])
                elif size == "4B":
                    folder = P1/"ablations"/seed
                    seal = load(folder/"seal.json", p1seal[f"ablations/{seed}/seal.json"])
                    rows = load(folder/(split+".json"), seal[split])
                else:
                    folder = Path(p4["run"])/"blind"/split
                    seal = load(folder/"seal.json", p4["blind"][split])
                    rows = load(folder/(seed+".json"), seal[seed])
                out = []
                for it, d, row in zip(items, decisions, rows, strict=True):
                    if row["id"] != d["id"]:
                        raise ValueError("Endpoint order")
                    old = row["predictions"]
                    pred = {k:old[k] for k in ("Init","SFT-Cyclic","R-Marked")}
                    n = len(it["options"])
                    pred["FrameGuard-R1"] = old["R-Marked"] if d["index"] is None else [d["index"]]*n
                    if d["frame"] == geo.BODY and pred["FrameGuard-R1"] != old["Init"]:
                        raise ValueError("Anatomical Init replay mismatch")
                    if split == "p5":
                        pred["Gemini Direct"] = old["Gemini Direct"]
                        for label, point in routes[size]["picks"].items():
                            pred[label] = old[point]
                            called = row["actions"][point]
                            pred[label+" R1"] = pred["FrameGuard-R1"] if called else old["SFT-Cyclic"]
                    if any(len(v)!=n or any(type(x)!=int or not (-1<=x<n) for x in v) for v in pred.values()):
                        raise ValueError("Bad cyclic endpoint")
                    out.append(dict(id=d["id"], predictions=pred))
                name = f"blind/{split}/{size}/{seed}.json"
                files[name] = write(run/name, out)
    drafts = load(COL/"frozen_drafts.json", load(COL/"draft_seal.json")["sha256"])
    universe = {hashlib.sha256((d["key"]+"|"+f).encode()).hexdigest()[:24] for d in drafts for f in ("body","screen")}
    available = {i["id"] for i in items}
    if len(universe)!=800 or not available <= universe:
        raise ValueError("P5 public universe")
    missing = sorted(universe-available)
    files["coverage.json"] = write(run/"coverage.json", dict(public_universe=800, available=624, missing_ids=missing))
    seal = dict(protocol=protocol_hash, files=files, frames=counts, run=str(run),
                scope="All available official and P5-312 endpoints; CrossConsensus coverage unverified")
    write(run/"blind/seal.json", seal)
    return run


def benchmark_rows(available, unforwarded):
    """Return source group and one or two (public ID, correct index) pairs per unit."""
    sets = {}
    official = ROOT/"data/annotations/native_official_v3"
    gold_hashes = load(official/"manifest.json")["outputs"]
    for split, prefix in (("dev","val"),("test","test")):
        path = official/(prefix+"_gold.jsonl")
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != gold_hashes[path.name]:
            raise ValueError("Changed official labels")
        answers = {r["id"]:ord(r["answer"])-65 for r in map(json.loads,data.splitlines())}
        sets[split] = [(i["source_group"], [(i["id"],answers[i["id"]])]) for i in load(PUBLIC/(split+".json"))]

    r0 = ROOT/"reports/v2_r0_readiness"
    manifest = load(r0/"seal.json", "65d88345b502ed724d2774f4d80fc1efb71cdc0c313a5bb3b773ba59c17c188a")
    refs = {}
    for frame in ("body","screen","pairs"):
        name = "p5_cross_consensus_"+frame+".json"
        refs[frame] = load(r0/name,manifest[name])["records"]
    coverage = {}
    def project(name, records, fields):
        missing = []
        kept = []
        for record in records:
            ids = {field: record[field] for field in fields}
            if set(ids.values()) <= available:
                kept.append(record)
            elif set(ids.values()) <= (available | unforwarded):
                missing.append(ids)
            else:
                raise ValueError("R0 member outside sealed candidate universe")
        coverage[name] = dict(covered_n=len(kept), missing_unforwarded_n=len(missing),
                              total_r0_n=len(records), missing_members=missing)
        return kept

    choices = {}
    for frame in ("body","screen"):
        entries = []
        for r in project("consensus_covered/"+frame, refs[frame], ["id"]):
            y = [o.strip().casefold() for o in r["options"]].index(r["answer"])
            choices[r["id"]] = (r["id"],y)
            entries.append((r["source_group"],[choices[r["id"]]]))
        sets["consensus_covered/"+frame] = entries
    pairs = refs["pairs"]
    for suffix in ("body", "screen", "both", "same", "opposite"):
        members = pairs if suffix in ("body", "screen", "both") else [r for r in pairs if r["relation"] == suffix]
        project("consensus_covered/pairs/"+suffix, members, ["body_id", "screen_id"])
    for r in pairs:
        if not {r["body_id"], r["screen_id"]} <= available:
            continue
        body,screen = choices[r["body_id"]], choices[r["screen_id"]]
        for suffix, values in (("body",[body]),("screen",[screen]),("both",[body,screen]),
                               (r["relation"],[body,screen])):
            sets.setdefault("consensus_covered/pairs/"+suffix,[]).append((r["source_group"],values))
    pre = OLD/"p5_final_preflight_20261209T150306Z_pengxingchen-91"
    audit = load(pre/"audit.json","3968f0faa06153a7f48800782debab38e3041fa84dc2b865835b5b3b77b60feb")
    groups = {r["key"]:r["proposed_cluster"] for r in load(pre/"metadata_group_proposal.json",audit["proposal_sha256"])}
    pairs = load(ROOT/"reports/paper_p5_gemini_only/pairs.json",audit["source_pairs"])
    for r in pairs:
        pair = [(r[f]["id"],"ABCD".index(r[f]["choice"])) for f in ("body","screen")]
        for f,values in (("body",pair[:1]),("screen",pair[1:]),("both",pair)):
            sets.setdefault("P5-312/"+f,[]).append((groups[r["pair_id"]],values))
        if r["family"] == "human2":
            relation = "same" if r["body"]["answer"].lower() == r["screen"]["answer"].lower() else "opposite"
            sets.setdefault("P5-312/"+relation, []).append((groups[r["pair_id"]], pair))
    return sets, coverage


def statistics(rows, banks):
    import numpy as np
    groups, ix = np.unique([g for g,_ in rows],return_inverse=True)
    draws = np.random.default_rng(20260920).multinomial(len(groups),np.full(len(groups),1/len(groups)),2000)
    denom = draws @ np.bincount(ix)
    def interval(array):
        sums = np.bincount(ix,weights=array.mean(axis=0))
        return np.quantile(100*(draws@sums)/denom,[.025,.975]).round(9).tolist()
    result = dict(n=len(rows), groups=len(groups))
    for metric in ("Vanilla","Circular"):
        hits = {}
        entry = result[metric] = dict(arms={},paired={})
        for arm in banks[0][rows[0][1][0][0]]:
            arrays = [[all(all(x==y for x in (bank[k][arm][:1] if metric=="Vanilla" else bank[k][arm]))
                           for k,y in unit) for _,unit in rows] for bank in banks]
            a = hits[arm] = np.array(arrays,int)
            entry["arms"][arm] = dict(correct=a.sum(1).tolist(),accuracy=float(a.mean()),ci95_pct=interval(a))
        for arm,base in comparisons(hits):
            diff = hits[arm]-hits[base]
            entry["paired"][arm+" minus "+base] = dict(fixed=(diff>0).sum(1).tolist(),
                    harmed=(diff<0).sum(1).tolist(),delta_pp=float(100*diff.mean()),ci95_pp=interval(diff))
    return result


def comparisons(arms):
    return [(a,b) for a in ("FrameGuard-R1","Init") for b in ("SFT-Cyclic","R-Marked","Init","Gemini Direct")
            if b in arms and b!=a] + [(x+" R1",x) for x in ("Balanced-Pareto","High-Accuracy") if x in arms]


def grade(run):
    seal_sha = "539dc02c41e0a9b3d941bcbde7ce4b890a8604ea1e848fec87816a043811bf0f"
    seal = load(run/"blind/seal.json", seal_sha)
    protocol = load(run/"protocol.json", seal["protocol"])
    parser = hashlib.sha256(Path(geo.__file__).read_bytes()).hexdigest()
    if parser != protocol["parser_sha256"]:
        raise ValueError("Frozen parser changed")
    files = {name: load(run/name, sha) for name, sha in seal["files"].items()}
    banks = {}
    for split, n in (("dev",556), ("test",1107), ("p5",624)):
        ids = {r["id"] for r in files[f"geometry/{split}.json"]}
        for size in ("4B","9B"):
            pack = []
            for seed in SEEDS:
                rows = files[f"blind/{split}/{size}/{seed}.json"]
                bank = {r["id"]:r["predictions"] for r in rows}
                if len(rows) != n or len(ids) != n or bank.keys() != ids:
                    raise ValueError("Incomplete sealed endpoint")
                pack.append(bank)
            banks[split,size] = pack
    missing = files["coverage.json"]["missing_ids"]
    benchmarks, coverage = benchmark_rows(set(banks["p5","4B"][0]), set(missing))
    result = {}
    for name,rows in benchmarks.items():
        split = name if name in ("dev","test") else "p5"
        result[name] = {size:statistics(rows,banks[split,size]) for size in ("4B","9B")}
    return dict(status="graded", blind_seal_sha256=seal_sha, parser_sha256=parser,
                seeds=protocol["seeds"], bootstrap_draws=2000, bootstrap_seed=20260920,
                missing_candidate_ids=missing, coverage=coverage, results=result)


if __name__ == "__main__":
    import sys
    if len(sys.argv)==1:
        blind()
    elif len(sys.argv) in (3,4) and sys.argv[1]=="grade":
        run = Path(sys.argv[2])
        write(Path(sys.argv[3]) if len(sys.argv)==4 else run/"metrics.json",grade(run))
    else:
        raise SystemExit("usage: v2_r1_evaluate.py [grade RUN [OUTPUT]]")
