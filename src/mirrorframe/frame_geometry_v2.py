"""Interpret public question text and tool geometry for the R1 blind evaluator.

The parser takes only display text. Operators return an original-option index,
a signed screen or anatomical confidence margin, and inspectable geometry flags.
"""
import math
import re


BODY = "egocentric_body"
IMAGE = "allocentric_screen_image"
RELATIVE = "allocentric_screen_relative"
OTHER = "ambiguous_or_other"
PART = (r"(?:hand|arm|leg|foot|feet|paw|ear|eye|wing|hoof|hooves|limb|claw|"
        r"forearm|foreleg|hindleg|forelimb|hindlimb|flipper|wrist|ankle|knee|shoulder|elbow|finger|antler|horn)s?")


def side(text):
    left = bool(re.search(r"\bleft\b|左", text, re.I))
    right = bool(re.search(r"\bright\b|右", text, re.I))
    return None if left == right else ("left" if left else "right")


def parse_reference_frame(question: str, options: list[str]):
    if {side(opt) for opt in options} != {"left", "right"}:
        return OTHER
    q = " ".join(question.casefold().replace("’", "'").split())
    # A relative clause can locate the subject without changing which limb is asked for.
    # Exclude an explicitly disowned reference frame in a contrastive preamble.
    q = re.sub(r"(?:not (?:from |relative to )?the (?:viewer|observer|image)[^,;]*[,;]|不(?:是|从)(?:画面|观察者)[^，,。]*[，,。])", "", q)
    main_body = re.search(r"\bwhich\s+(?:(?:single|front|hind|back|raised)\s+)?" + PART + r"\b", q)
    which = re.search(r"\bwhich\b", q)
    if which:
        clause = q[which.end():].split("?")[0]
        if re.match(r"\s*(?:of |[a-z]+(?:'s)? )?[^,]{0,75}?\b" + PART + r"\b", clause):
            # 'which side ... is the hand' asks about a side, not an anatomical part.
            first_side = re.search(r"\b(?:side|half|cent(?:er|re)line)\b", clause)
            first_part = re.search(r"\b" + PART + r"\b", clause)
            if first_part and (not first_side or first_part.start() < first_side.start()):
                return BODY
    image = re.search(r"\b(?:which|what|left or right|left|right)\s+(?:hand\s+)?(?:side|half) of (?:the |this )?(?:image|photo(?:graph)?|picture|frame|screen)\b|vertical cent(?:er|re)line|(?:画面|图像|图片|照片)(?:的)?(?:左侧还是右侧|左半|右半|哪一?侧|垂直中线)", q)
    relative = re.search(r"(?:viewer|observer|camera|screen|image)'?s? (?:perspective|view|left|right).*?(?:left|right|\bof\b)|(?:from|as seen by) the (?:viewer|observer).*?(?:left|right)|从.{0,12}(?:视角|角度).{0,70}(?:左|右)", q)
    cues = [(m.start(), f) for m, f in ((main_body, BODY), (image, IMAGE), (relative, RELATIVE)) if m]
    if cues:
        # Explicit image boundary in a viewer-perspective preamble.
        if image and relative and (not main_body or image.start() < main_body.start()):
            return IMAGE
        return min(cues)[1]
    if (re.search(r"\bwhich\b[^?]{0,90}\b" + PART + r"\b|\bown (?:left|right)|自身.{0,8}[左右]|哪(?:只|条|一只|一条)[手脚腿爪眼耳翼]", q)
            or len(options) == 4 and all(re.search(r"\b(front|fore|hind|rear|back)\b|前|后", o, re.I) for o in options)):
        return BODY
    return OTHER


def box(coords, size):
    if not isinstance(coords, (tuple, list)) or len(coords) != 4:
        return None
    if any(type(x) not in (int, float) or not math.isfinite(x) for x in (*coords, *size)) or min(size) <= 0:
        return None
    x, y, u, v = [a / size[i % 2] for i, a in enumerate(coords)]
    return (x, y, u, v) if 0 <= x < u <= 1 and 0 <= y < v <= 1 else None


def result(index=None, margin=None, flag="unavailable"):
    return dict(index=index, margin=margin, flags=[flag])


def screen_geometry(frame, options, target, owner=None):
    if frame not in (IMAGE, RELATIVE) or target is None:
        return result()
    center = (target[0] + target[2]) / 2
    flag = "clean"
    if frame == IMAGE:
        margin = 2 * (center - .5)
        if target[0] < .5 < target[2]:
            if abs(margin) < .08 and not math.isclose(abs(margin), .08, abs_tol=1e-15, rel_tol=0):
                return result(None, margin, "centerline_ambiguous")
            flag = "straddle_resolved"
    else:
        if owner is None:
            return result()
        margin = (center - (owner[0] + owner[2]) / 2) / max((owner[2] - owner[0]) / 2, .05)
        if abs(margin) < .08 and not math.isclose(abs(margin), .08, abs_tol=1e-15, rel_tol=0):
            return result(None, margin, "low_margin")
    matches = [i for i, opt in enumerate(options) if side(opt) == ("right" if margin > 0 else "left")]
    return result(matches[0], margin, flag) if len(matches) == 1 else result()


def body_geometry(item, observation, pose):
    from native_joint_evidence import anatomical_option, eligible
    from native_semantic_evidence import anatomical_evidence, compatible, pose_features
    from pathlib import Path

    if eligible(item):
        target = box(pose.get("target_box"), (1000, 1000))
        if not target:
            return result()
        width, height = target[2] - target[0], target[3] - target[1]
        hits = []
        for name, point in pose["paw_centers"].items():
            x, y = (p / 1000 for p in point)
            clearance = min((x-target[0])/width, (target[2]-x)/width,
                            (y-target[1])/height, (target[3]-y)/height)
            if clearance >= 0:
                hits.append((name, 2*clearance))
        if len(hits) != 1:
            return result(None, 0., "multi_limb_overlap" if hits else "unavailable")
        name, margin = hits[0]
        return result([anatomical_option(o) for o in item["options"]].index(name),
                      margin, "clean" if margin else "low_margin")
    if observation["status"] == "ok" and compatible(item):
        source, direction, strength = anatomical_evidence(item, observation, Path(item["tool_record"]).parents[1])
        if direction:
            if source == "rtmw_joint_envelope":
                strength = abs(float(pose_features(observation["tool"], item["part"])[0]))
            return result([side(o) for o in item["options"]].index(direction), strength,
                          "clean" if strength else "low_margin")
        return result(None, 0., "low_margin")
    if "owner" in str(observation.get("failure", "")).lower():
        return result(flag="owner_ambiguous")
    return result()
