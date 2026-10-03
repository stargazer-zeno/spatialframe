from collections import Counter
import math

from .geometry import box_valid, iou, screen_relation
from .io import read_jsonl, write_json, write_jsonl


def validate_annotation(row):
    errors = []
    if row.get("status") != "submitted" or not (row.get("annotator_id") or "").strip():
        errors.append("requires submitted status and named annotator")
    if type(row.get("answerable")) is not bool:
        errors.append("answerable must be a boolean")
    if row.get("visibility") not in ("visible", "partial", "occluded", "uncertain"):
        errors.append("invalid visibility")
    w, h = row.get("image_width", 0), row.get("image_height", 0)
    if any(type(v) is not int or v <= 0 for v in (w, h)):
        return errors + ["image dimensions must be positive integers"]
    if not isinstance(row.get("keypoints", {}), dict):
        return errors + ["keypoints must be a mapping"]
    if row.get("answerable"):
        for name in ("target_box", "owner_box"):
            if not box_valid(row.get(name), w, h):
                errors.append(f"invalid {name} in original-image pixels")
        if row.get("identity") not in ("left", "right"):
            errors.append("human pilot requires left/right identity")
        for name in ("target_description", "owner_description"):
            if not (row.get(name) or "").strip():
                errors.append(f"missing {name}")
    elif row.get("answerable") is False and not (row.get("notes") or "").strip():
        errors.append("unanswerable needs a reason")
    for name, point in row.get("keypoints", {}).items():
        if point is None:
            continue
        if not isinstance(point, list) or len(point) != 2 or any(isinstance(x, bool) or not isinstance(x, (float, int)) or not math.isfinite(x) for x in point):
            errors.append(f"invalid keypoint {name}")
        elif not (0 <= point[0] <= w and 0 <= point[1] <= h):
            errors.append(f"keypoint outside image: {name}")
    return errors


def index_unique(rows):
    index = {}
    for row in rows:
        if row["sample_id"] in index:
            raise ValueError("duplicate sample_id")
        index[row["sample_id"]] = row
    return index


def review_annotations(packet_path, a_path, b_path, output):
    packet = index_unique(read_jsonl(packet_path))
    aa, bb = index_unique(read_jsonl(a_path)), index_unique(read_jsonl(b_path))
    if set(aa) != set(packet) or set(bb) != set(packet):
        raise ValueError("both submissions must cover exactly the blind packet")
    issues, agreed, compared = [], 0, 0
    for sid, source in packet.items():
        a, b = aa[sid], bb[sid]
        errors = validate_annotation(a) + validate_annotation(b)
        if a.get("annotator_id") == b.get("annotator_id"):
            errors.append("independent annotator IDs required")
        for field in ("image", "question", "image_width", "image_height"):
            if a.get(field) != source[field] or b.get(field) != source[field]:
                errors.append(f"packet field changed: {field}")
        if not errors:
            if a["answerable"] != b["answerable"]:
                errors.append("answerability disagreement")
            if a["answerable"] and b["answerable"]:
                compared += 1
                agreed += int(a["identity"] == b["identity"])
                if a["identity"] != b["identity"]:
                    errors.append("identity disagreement")
                for field in ("target_box", "owner_box"):
                    if iou(a[field], b[field]) < 0.5:
                        errors.append(f"{field} IoU < 0.5")
            if a["visibility"] != b["visibility"]:
                errors.append("visibility disagreement")
        issues.append({"sample_id": sid, "issues": errors,
            "status": "needs_adjudication" if errors else "ready_for_adjudication"})
    report = {"samples": len(packet), "identity_compared": compared,
        "identity_agreement": agreed / compared if compared else None,
        "issue_counts": dict(Counter(x for r in issues for x in r["issues"])),
        "human_adjudication_required": True}
    write_json(output, {**report, "items": issues})
    return report


def export_pairs(adjudicated_path, selection_path, output):
    """Adjudication is an explicit human artifact, never auto-produced by agreement."""
    selection = index_unique(read_jsonl(selection_path))
    rows, skipped = [], []
    for row in index_unique(read_jsonl(adjudicated_path)).values():
        sid = row["sample_id"]
        src = selection[sid]
        if row.get("image") != src["image"] or row.get("image_width") != src.get("width", row.get("image_width")) or row.get("image_height") != src.get("height", row.get("image_height")):
            raise ValueError(f"{sid}: image or dimensions differ from selection")
        if row.get("status") != "adjudicated" or not row.get("adjudicator_id") or len(set(row.get("reviewer_ids", []))) < 2:
            raise ValueError(f"{sid}: independent review and adjudication required")
        errors = validate_annotation({**row, "status": "submitted", "annotator_id": row["adjudicator_id"]})
        if errors:
            raise ValueError(f"{sid}: {errors}")
        if not row["answerable"]:
            skipped.append({"sample_id": sid, "reason": "unanswerable"})
            continue
        upper = src["part"] == "human_upper_limb"
        keys = ("left_shoulder", "right_shoulder") if upper else ("left_hip", "right_hip")
        points = [row["keypoints"].get(k) for k in keys]
        if any(p is None for p in points):
            skipped.append({"sample_id": sid, "reason": "anchor_not_visible"})
            continue
        anchor = [(points[0][i] + points[1][i]) / 2 for i in (0, 1)]
        tolerance = max(2, 0.02 * (row["owner_box"][2] - row["owner_box"][0]))
        screen = screen_relation(row["target_box"], anchor, tolerance)
        if screen == "unknown":
            skipped.append({"sample_id": sid, "reason": "near_screen_boundary"})
            continue
        # Pair wording must be explicitly reviewed, not synthesized from gold identity.
        questions = row.get("pair_questions", {})
        if not row.get("pair_verified") or not all(questions.get(k, "").strip() for k in ("body", "screen")):
            raise ValueError(f"{sid}: two human-verified same-target questions required")
        for frame, answer in (("body", row["identity"]), ("screen", screen)):
            rows.append({"sample_id": sid + "_" + frame, "pair_id": sid,
                "source_group": src["source_group"], "image": src["image"], "split": src["pilot_split"],
                "family": "human2", "frame": frame, "question": questions[frame],
                "semantic_answer": answer, "options": ["A. Left", "B. Right"],
                "target_box": row["target_box"], "owner_box": row["owner_box"],
                "body_identity": row["identity"], "anchor": anchor,
                "keypoints": row["keypoints"], "visibility": row["visibility"], "evidence_verified": True,
                "reviewer_ids": row["reviewer_ids"], "adjudicator_id": row["adjudicator_id"]})
    write_jsonl(output, rows)
    write_json(str(output) + ".report.json", {"pairs": len(rows)//2, "skipped": skipped})
    return {"pairs": len(rows)//2, "skipped": len(skipped)}
