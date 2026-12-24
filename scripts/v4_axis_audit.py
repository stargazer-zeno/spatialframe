"""Audit S2 vs local SymPL disagreement without labels or images.

Run python -B -I scripts/v4_axis_audit.py NEW_DIR [--rows] from any directory.
Pinned Git observations -> statistics and SVG, optionally local anonymous rows.
"""
import argparse
from collections import Counter
import gzip
from hashlib import sha256
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from mirrorframe.verification_v4 import iou, positive_mass, projection
from v4_github_check import DATA, MANIFEST, REPORT, raw, require, unpack

MATCH = REPORT / "v4_s3h_spatial/matched"
PRED_SHA = "39558f84c8eec78438e51e5c3b8cc7d3db4e29a8b8dbcab279f166ce37f39dc3"
RELATIONS = {"orientation_in_front_of": "REL_VIS", "orientation_on_the_left": "REL_LR"}
SEED, DRAWS = 20261224, 10000
# Descriptive cuts shared by both axes. None is used to select a prediction.
FEATURES = {
    "conflict": "Different candidate options (top 4)",
    "change": "Posterior differs from first",
    "weak": "Heading mass at most 0.75",
    "near": "Within one propagated scale",
    "angular": "Heading alone reaches boundary",
    "depth": "Depth alone reaches boundary",
    "lateral": "Lateral position reaches boundary",
    "overlap": "Leading role boxes overlap (IoU ≥ 0.75)",
}


def compare(a, b):
    if a not in {-1, 0, 1} or b not in {-1, 0, 1}:
        raise ValueError("invalid semantic prediction")
    if -1 in (a, b):
        return "missing"
    return "different" if a != b else "same"


def tally(rows, left="none", right="sympl"):
    counts = Counter(compare(r[left], r[right]) for r in rows)
    return {s: counts[s] for s in ("same", "different", "missing")}


def first_pair(a, b, front):
    """Distance to the decision boundary when changing one input at a time."""
    theta, sigma = a["fusion"]["mu_fuse"], a["fusion"]["sigma_theta"]
    dx, _, dz = np.subtract(b["p"], a["p"])
    c, s = math.cos(theta), math.sin(theta)
    u, v = (-s, -c) if front else (-c, s)
    distance = abs(u * dx + v * dz)
    orth = abs(-v * dx + u * dz)
    # Coincident XZ points have no bearing. A rotation cannot separate them.
    coincident = bool(dx == 0 and dz == 0)
    turn = None if coincident else math.atan2(distance, orth)
    sx, _, sz = np.hypot(a["sigma_p"], b["sigma_p"])
    x_step, z_step = abs(u) * sx, abs(v) * sz
    total = math.hypot(x_step, z_step, orth * sigma)
    mass = positive_mass(a["oa"], theta)
    return dict(axis_gap=float(distance), coincident=coincident,
                turn_deg=None if coincident else math.degrees(turn),
                sigma_deg=math.degrees(sigma), mass=mass,
                x_step=float(x_step), z_step=float(z_step), spread=total,
                near=bool(distance <= total), angular=not coincident and turn <= sigma,
                depth=bool(distance <= z_step), lateral=bool(distance <= x_step),
                weak=mass <= .75, overlap=bool(iou(a["box"], b["box"]) >= .75))


def geometry(q, decision):
    """Collapse heading pairs analytically and verify the sealed S2 posterior."""
    pairs = q["pairs"]
    old = decision["rules"]["none"]
    require(len(pairs) <= 8 and not old["actions"], "unexpected support or cost")
    if not pairs:
        require(old["y"] == -1 and old["p"] is None, "empty support")
        return {}
    contributions, weights, nonzero = [], [], set()
    for i, j, sign, score in pairs[:4]:
        a, b = (q["objects"][str(k)] for k in (i, j))
        theta = a["fusion"]["mu_fuse"]
        bit, margin = projection(a, b, q["relation"], theta)
        require(sign == bit and i != j and a["box"] != b["box"], "invalid candidate")
        weight = max(score, 1e-9) ** 2
        weights.append(weight)
        if margin > 0:
            nonzero.add(bit)
        contributions.append(weight * (2 * sign - 1) * margin *
                             (2 * positive_mass(a["oa"], theta) - 1))
        if len(weights) == 1:
            require(abs(margin - q["raw"]) < 1e-8, "first margin mismatch")
            features = first_pair(a, b, q["relation"] == "REL_VIS")
    p = .5 + .5 * math.fsum(contributions) / math.fsum(weights)
    first = pairs[0][2]
    choice = first if abs(p - .5) <= 1e-12 else int(p > .5)
    require(abs(p - old["p"]) < 1e-10 and choice == old["y"], "collapsed posterior")
    opposite = [v for v in pairs[:4] if v[2] != first]
    require(choice == first or opposite, "unanimous proposals flipped")
    i, j = pairs[0][:2]
    features.update(n_pairs=len(pairs), conflict=bool(opposite),
                    strict_conflict=len(nonzero) == 2,
                    any_conflict=any(v[2] != first for v in pairs),
                    ref_only=any(x != i and y == j for x, y, *_ in opposite),
                    target_only=any(x == i and y != j for x, y, *_ in opposite),
                    both_roles=any(x != i and y != j for x, y, *_ in opposite),
                    change=choice != first, margin=q["raw"], certainty=abs(2 * p - 1),
                    conflict_type=("opposed" if opposite else
                                   "single" if len(pairs) == 1 else "unanimous"))
    return features


def load_rows():
    manifest = json.loads(raw(DATA / "manifest.json", MANIFEST))
    pins = {"manifest": MANIFEST, "matched": PRED_SHA}

    def read(name):
        pins[name] = manifest["uncompressed_sha256"][name]
        data = unpack(DATA / name, pins[name])
        return list(map(json.loads, data.splitlines())) if ".jsonl." in name else json.loads(data)

    groups = read("groups.json.gz")
    queries = read("s2_geometry.json.gz")
    decisions = read("s2_decisions.json.gz")
    matched = json.loads(gzip.decompress(raw(MATCH / "predictions.json.gz", PRED_SHA)))
    require(len(queries) == len(matched) == 915 and
            {q["id"] for q in queries} == set(matched), "duplicate or incomplete cohort")
    scenes = read("s3d_predictions.jsonl.gz")
    controls = {s["uid"]: s["answers"] for s in scenes}
    require(len(controls) == len(scenes) == 6823, "S3d coverage")
    rows, supported = [], 0
    for q, d in zip(queries, decisions, strict=True):
        uid = q["id"]
        ds, subset, group, exposed = groups[uid]
        ans = matched[uid]["answers"]
        require(uid == d["id"] and not exposed and ds in {"3DSRBench", "HSSD"}
                and RELATIONS[subset] == q["relation"], "misaligned or exposed item")
        require(d["rules"]["none"]["y"] == ans["none"] and
                ans["first"] == (q["pairs"][0][2] if q["pairs"] else -1), "answer drift")
        features = geometry(q, d)
        supported += bool(features)
        if ds != "3DSRBench":
            continue
        selected = {k: ans[k] for k in ("first", "none", "sympl", "analytic", "pixel",
                                         "s3d", "raw", "color", "all")}
        options = (("in front of", "behind") if q["relation"] == "REL_VIS" else
                   ("on the left", "on the right"))
        for mode in ("joint", "independent", "planar"):
            answer = controls[uid][mode]["answer"]
            selected["s3d_" + mode] = -1 if answer is None else options.index(answer)
        require(selected["s3d_joint"] == ans["s3d"], "S3d semantic mapping")
        for action in ("joint", "mirror"):
            rule = d["rules"][action]
            selected[action] = rule["y"] if rule["actions"] else -1
        rows.append(dict(id=uid, group=group, relation=q["relation"],
                         outcome=compare(ans["none"], ans["sympl"]), **selected, **features))
    require(supported == 901 and len(rows) == 687 and len({r["group"] for r in rows}) == 310,
            "unexpected cohort size")
    return rows, pins


def differences(y, flags, groups):
    """Resample whole sources, giving each question weight one within a draw."""
    _, idx = np.unique(groups, return_inverse=True)
    n = int(idx.max()) + 1
    sampled = np.random.default_rng(SEED).integers(0, n, size=(DRAWS, n))
    frequency = np.stack([np.bincount(i, minlength=n) for i in sampled])
    stats = {}
    for name, flag in flags.items():
        table = []
        sides = {}
        for value in (True, False):
            keep = flag == value
            num = np.bincount(idx, weights=keep * y, minlength=n)
            den = np.bincount(idx, weights=keep, minlength=n)
            sides["yes" if value else "no"] = dict(
                different=int(num.sum()), n=int(den.sum()), groups=int(np.count_nonzero(den)))
            table.append([num, den])
        counts = np.asarray(table)
        totals = np.concatenate([counts.sum(axis=2, keepdims=True),
                                 (counts.reshape(4, n) @ frequency.T).reshape(2, 2, DRAWS)], axis=2)
        use = (totals[:, 1] > 0).all(axis=0)
        rates = totals[:, 0, use] / totals[:, 1, use]
        delta = 100 * (rates[0] - rates[1])
        sides.update(valid_draws=int(use[1:].sum()), gap_pp=None, ci95_pp=None)
        if use[0]:
            sides["gap_pp"] = round(float(delta[0]), 4)
            if use[1:].all():
                sides["ci95_pp"] = np.percentile(delta[1:], [2.5, 97.5]).round(4).tolist()
        stats[name] = sides
    return stats


def summarize(rows):
    common = [r for r in rows if r["outcome"] != "missing"]
    changes = [r for r in common if r["outcome"] == "different"]
    supported = [r for r in rows if "conflict" in r]
    strata = {}
    for keys, part in [(("near", "angular", "depth", "lateral"),
                        [r for r in common if not r["coincident"]]),
                       (("conflict", "change", "weak", "overlap"), common)]:
        strata.update(differences(np.array([r["outcome"] == "different" for r in part]),
                                  {k: np.array([r[k] for r in part]) for k in keys},
                                  [r["group"] for r in part]))
    sections = {}
    for outcome in ("same", "different"):
        part = [r for r in common if r["outcome"] == outcome]
        detail = dict(n=len(part), groups=len({r["group"] for r in part}))
        for k in (*FEATURES, "coincident", "strict_conflict", "any_conflict", "ref_only", "target_only", "both_roles"):
            detail[k] = sum(r[k] for r in part)
        for k in ("axis_gap", "sigma_deg", "turn_deg", "mass", "margin", "certainty"):
            detail[k + "_quartiles"] = np.percentile(
                [r[k] for r in part if r[k] is not None], [25, 50, 75]).round(6).tolist()
        detail["mechanisms"] = dict(Counter(
            f"{r['conflict_type']}/angle{int(r['angular'])}/depth{int(r['depth'])}"
            for r in part if not r["coincident"]))
        for method in ("first", "analytic", "pixel", "s3d", "color", "raw",
                       "joint", "mirror", "all"):
            detail[method] = tally(part, "none", method)
        for mode in ("independent", "planar"):
            detail["s3d_vs_" + mode] = tally(part, "s3d", "s3d_" + mode)
        detail["unchallenged"] = sum(not r["coincident"] and not r["conflict"] and not r["angular"] and
                                     not r["depth"] and not r["lateral"] for r in part)
        sections[outcome] = detail
    cross = {}
    for a, b in (("none", "first"), ("none", "analytic"), ("sympl", "analytic"),
                 ("sympl", "pixel"), ("analytic", "pixel"), ("sympl", "raw"),
                 ("none", "raw"), ("none", "s3d"), ("none", "joint"),
                 ("none", "mirror"), ("none", "all"), ("s3d", "s3d_independent"),
                 ("s3d", "s3d_planar")):
        cross[a + "_vs_" + b] = tally(rows, a, b)
    return dict(n=len(rows), groups=len({r["group"] for r in rows}), **tally(rows),
                s2_missing=sum(r["none"] < 0 for r in rows),
                sympl_missing=sum(r["sympl"] < 0 for r in rows),
                support=dict(Counter(r["conflict_type"] for r in supported)),
                flips=sum(r["change"] for r in supported),
                directions=dict(Counter(f"{r['none']}->{r['sympl']}" for r in changes)),
                sections=sections, pairwise=cross,
                strata=strata)


def analyze(rows):
    result = {}
    for relation, counts in (("REL_VIS", (252, 84, 4)), ("REL_LR", (264, 77, 6))):
        subset = [r for r in rows if r["relation"] == relation]
        require(tuple(tally(subset).values()) == counts, "snapshot coverage")
        result[relation] = summarize(subset)
    return result


def cross_axis(rows):
    """Front minus left/right disagreement rates, retaining sources shared by axes."""
    out = {}
    for a, b in (("none", "sympl"), ("s3d", "s3d_planar"), ("sympl", "analytic")):
        common = [r for r in rows if compare(r[a], r[b]) != "missing"]
        out.update(differences(np.array([r[a] != r[b] for r in common]),
                               {a + "_vs_" + b: np.array([r["relation"] == "REL_VIS"
                                                           for r in common])},
                               [r["group"] for r in common]))
    return out


def figure(result):
    """Standalone vector figure with counts and source-group intervals."""
    out = ['<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="786" '
           'viewBox="0 0 1120 786" role="img" aria-labelledby="title desc">',
           '<title id="title">3DSRBench prediction disagreement</title>',
           '<desc id="desc">Disagreement rates with and without each geometric '
           'condition. Only jointly answered items enter.</desc>',
           '<rect width="1120" height="786" fill="#f6f8fa"/>',
           '<g font-family="DejaVu Sans, Arial, sans-serif">']

    def label(x, y, text, size=15, color="#193147", bold=400, anchor="start"):
        out.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{bold}" '
                   f'fill="{color}" text-anchor="{anchor}">{text}</text>')

    label(36, 48, "Where do the two systems disagree?", 29, bold=700)
    label(36, 79, "S2 vs local SymPL   /   3DSRBench real images   /   Prediction differences only", 17)
    colors = {"REL_VIS": "#b24a19", "REL_LR": "#076c83"}
    for j, (rel, name) in enumerate((("REL_VIS", "Front / behind"), ("REL_LR", "Left / right"))):
        x, data = 36 + 540 * j, result[rel]
        label(x, 125, name, 19, colors[rel], 700)
        label(x, 153, f'{data["different"]} differ   ·   {data["same"]} agree   ·   '
              f'{data["missing"]} missing   /   {data["n"]}', 17)
    label(36, 211, "Geometric condition", 15, bold=700)
    label(460, 211, "With", 15, bold=700, anchor="end")
    label(570, 211, "Without", 15, bold=700, anchor="end")
    label(842, 188, "Disagreement gap (percentage points)", 15, bold=700, anchor="middle")
    bounds = [abs(b) for data in result.values() for s in data["strata"].values()
              for b in (s["ci95_pp"] or [s["gap_pp"] or 0.])]
    limit = max(20, math.ceil(max(bounds) / 20) * 20)

    def scale(v):
        return 842 + 187 * v / limit

    for i in range(-2, 3):
        x = scale(i * limit / 2)
        label(x, 212, f"{i * limit // 2:+}" if i else "0", 13, anchor="middle")
        out.append(f'<path d="M{x} 222v450" stroke="#9aabb6" stroke-width="{1.6 if not i else .45}"/>')
    for i, (key, title) in enumerate(FEATURES.items()):
        y = 244 + 56 * i
        label(36, y + 10, title, 15)
        for j, (rel, color) in enumerate(colors.items()):
            item = result[rel]["strata"][key]
            cy = y + 20 * j
            for col, name in ((460, "yes"), (570, "no")):
                side = item[name]
                label(col, cy + 4, f'{side["different"]}/{side["n"]}', 14, color, 600, "end")
            if item["gap_pp"] is None:
                label(1084, cy + 4, "n/a", 13, color, anchor="end")
                continue
            if item["ci95_pp"] is not None:
                lo, hi = map(scale, item["ci95_pp"])
                out.append(f'<path d="M{lo:.2f} {cy}H{hi:.2f}" stroke="{color}" stroke-width="2"/>')
            x = scale(item["gap_pp"])
            out.append(f'<circle cx="{x:.2f}" cy="{cy}" r="4.2" fill="{color}"/>')
            label(1091, cy + 4, f'{item["gap_pp"]:+.1f}', 14, color, 600, "end")
    label(36, 711, "Counts are disagreements / shared answers. Positive values mean more disagreement with the condition.", 15)
    label(36, 737, "Lines show exploratory 95% intervals from 10,000 source-group draws. Sparse strata may lack an interval.", 15)
    label(36, 763, "Boundary rows exclude coincident positions. Conditions overlap. No accuracy or error labels.", 15, bold=600)
    return "\n".join(out + ["</g></svg>"]) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--rows", action="store_true", help="also save local per-item diagnostic rows")
    args = parser.parse_args()
    rows, pins = load_rows()
    result = analyze(rows)
    data = dict(evidence_verified=False, seed=SEED, draws=DRAWS, inputs=pins,
                script=sha256(Path(__file__).read_bytes()).hexdigest(),
                checked=915, supported=901, real=result, front_minus_lr=cross_axis(rows))
    args.dest.mkdir(parents=True, exist_ok=False)
    (args.dest / "stats.json").write_text(
        json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    (args.dest / "disagreement.svg").write_text(figure(result), encoding="utf-8")
    if args.rows:
        with (args.dest / "rows.jsonl").open("x", encoding="utf-8") as stream:
            for row in rows:
                print(json.dumps(row, sort_keys=True, allow_nan=False), file=stream)
    for rel, r in result.items():
        print(rel, r["n"], "same/different/missing", r["same"], r["different"], r["missing"])
    print("Frozen posterior identity checked on 901 supported + 14 missing items. No labels read.")


if __name__ == "__main__":
    main()
