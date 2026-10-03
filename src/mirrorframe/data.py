import csv
import hashlib
import random
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

from .io import read_jsonl, write_json, write_jsonl, sha256, safe_image
from .semantics import gold_relation


def audit(root, output):
    root, output = Path(root), Path(output)
    summary = __import__("json").loads((root / "build_summary.json").read_text())
    with (root / "dedup_decisions.csv").open() as handle:
        decisions = list(csv.DictReader(handle))
    kept = {r["image"]: r for r in decisions if r["action"] == "keep"}
    errors, manifest, split_images, hashes = [], [], {}, defaultdict(list)
    split_stats = {}
    for split in ("train", "val", "test"):
        path = root / "vqa_files" / f"{split}.jsonl"
        rows = read_jsonl(path)
        digest = sha256(path)
        if digest != summary["output_jsonl_sha256"][path.name]:
            errors.append(f"JSONL hash mismatch: {split}")
        names = [r["image"] for r in rows]
        split_images[split] = set(names)
        if len(names) != len(set(names)):
            errors.append(f"repeated image in {split}")
        counts = Counter()
        for row in rows:
            try:
                name = row["image"]
                decision = kept[name]
                if decision["new_split"] != split:
                    raise ValueError("split differs from dedup decisions")
                file = safe_image(root / "images", name)
                digest = sha256(file)
                if digest != decision["sha256"]:
                    raise ValueError("image hash mismatch")
                with Image.open(file) as image:
                    width, height = image.size
                    image.verify()
                relation = gold_relation(row)
                counts[(decision["family"], relation)] += 1
                hashes[digest].append(name)
                manifest.append({"schema_version": "1.0", "sample_id": "mq_" + digest[:20],
                    "source_group": decision["source_group"], "image": name,
                    "sha256": digest, "width": width, "height": height,
                    "split": split, "legacy_split": decision["legacy_split"],
                    "family": decision["family"], "upstream_source": decision["upstream_source"],
                    "independent_final": False})
            except Exception as exc:
                errors.append(f"{row.get('image')}: {exc}")
        split_stats[split] = {"count": len(rows), "family_relation_counts": {f"{k[0]}/{k[1]}": v for k, v in sorted(counts.items())}}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        if split_images[a] & split_images[b]:
            errors.append(f"image overlap: {a}/{b}")
    group_splits = defaultdict(set)
    for row in manifest:
        group_splits[row["source_group"]].add(row["split"])
    if any(len(splits) > 1 for splits in group_splits.values()):
        errors.append("source_group overlaps splits")
    if any(len(names) > 1 for names in hashes.values()):
        errors.append("byte-identical images remain")
    all_rows = read_jsonl(root / "vqa_files/all.jsonl")
    joined = [r for s in ("train", "val", "test") for r in read_jsonl(root / f"vqa_files/{s}.jsonl")]
    import json
    if Counter(json.dumps(r, sort_keys=True) for r in joined) != Counter(json.dumps(r, sort_keys=True) for r in all_rows):
        errors.append("all.jsonl differs from split union")
    if sha256(root / "vqa_files/all.jsonl") != summary["output_jsonl_sha256"]["all.jsonl"]:
        errors.append("all.jsonl hash mismatch")
    report = {"schema_version": "1.0", "passed": not errors, "errors": errors,
        "splits": split_stats, "image_count": len(manifest),
        "small_images_short_side_lt128": sum(min(r["width"], r["height"]) < 128 for r in manifest),
        "legacy_sources_of_current_test": dict(Counter(r["legacy_split"] for r in manifest if r["split"] == "test")),
        "unknown_sources": sum(r["upstream_source"] == "unknown" for r in manifest),
        "near_duplicates_independently_reviewed": False, "gold_independently_reviewed": False}
    write_json(output / "audit.json", report)
    if errors:
        raise ValueError(f"audit failed; see {output / 'audit.json'}")
    write_jsonl(output / "manifest.jsonl", sorted(manifest, key=lambda r: r["sample_id"]))
    return report


def make_pilot(root, manifest_path, output, seed=20260920):
    """Stratify on split and limb, never on gold or model predictions."""
    root, output = Path(root), Path(output)
    manifest = read_jsonl(manifest_path)
    source = {r["image"]: r for r in read_jsonl(root / "vqa_files/all.jsonl")}
    selected = []
    rng = random.Random(seed)
    for split, n in (("train", 40), ("val", 20)):
        for part in ("human_upper_limb", "human_lower_limb"):
            pool = sorted((r for r in manifest if r["split"] == split and r["image"].startswith(part)), key=lambda r: r["sample_id"])
            chosen = rng.sample(pool, n)
            for row in chosen:
                selected.append({**row, "pilot_split": "train" if split == "train" else "dev", "part": part})
    write_jsonl(output / "selection.jsonl", selected)
    blind = []
    gold = []
    for row in selected:
        qa = source[row["image"]]
        blind.append({"schema_version": "1.0", "sample_id": row["sample_id"], "image": row["image"],
            "question": qa["question"], "image_width": row["width"], "image_height": row["height"],
            "target_box": None, "owner_box": None, "keypoints": {},
            "identity": None, "visibility": None, "answerable": None,
            "target_description": "", "owner_description": "", "difficulty_tags": [], "notes": "",
            "annotator_id": "", "status": "pending"})
        gold.append({"sample_id": row["sample_id"], "source_group": row["source_group"],
            "family": row["family"], "split": row["pilot_split"], **qa})
    write_jsonl(output / "blind_packet.jsonl", blind)
    write_jsonl(output / "gold_private.jsonl", gold)
    write_json(output / "selection_meta.json", {"seed": seed, "counts": dict(Counter(r["pilot_split"] for r in selected)),
        "sampling": "current split x upper/lower limb; no labels or predictions used",
        "independent_final": False, "manifest_sha256": sha256(manifest_path)})
    return {"count": len(selected), "output": str(output)}
