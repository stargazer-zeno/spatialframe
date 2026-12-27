"""Draw the paired MQ89 training contrasts from public statistics.

python3 -BI scripts/mq89_chart.py SUMMARY REPLAY NEW_SVG
"""
import json
from pathlib import Path
import sys
from xml.sax.saxutils import escape


def render(summary, replay):
    p = summary["primary"]
    q = summary["strict"]
    a = replay["queries"]
    if summary["plan"] != replay["plan"] or p["n"] != 6996 or q["n"] != 40 or a["n"] != 42:
        raise ValueError("inconsistent archives")
    ink, slate, teal, orange = "#102E44", "#465F72", "#007968", "#B34C21"
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1100 610" width="1100" height="610">',
             '<title>VISOR training data. Comparing object shape changes with fixed hand boxes.</title>',
             '<g font-family="DejaVu Sans, sans-serif">']

    def text(x, y, s, size=16, bold=400, color=ink, anchor="start"):
        parts.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{bold}" '
                     f'text-anchor="{anchor}" fill="{color}">{escape(str(s))}</text>')

    def rect(x, y, w, h, c):
        parts.append(f'<rect x="{x:.2f}" y="{y}" width="{w:.2f}" height="{h}" fill="{c}"/>')

    rect(0, 0, 1100, 610, "#FCFCFA")
    text(36, 36, "SPATIALFRAME / MQ89     •     VISOR TRAINING ANNOTATIONS", 14, 700, teal)
    text(36, 82, "What does a more precise object outline buy?", 32, 700)
    text(36, 117, "Fixed hand boxes and centers throughout. Each query asks which hand touches one object.", 17, 400, slate)
    rect(36, 143, 1028, 1, "#BBCDCE")
    text(36, 180, "Annotated regions", 20, 700)
    text(36, 208, "Both queries correct, out of 6,996 frames", 16, 400, slate)
    text(753, 180, "Predicted regions", 20, 700)
    text(753, 208, "Correct out of 42 queries", 16, 400, slate)
    rect(716, 165, 1, 313, "#BBCDCE")
    for i, (k, label) in enumerate(zip("BPRCVH", ("Original box", "Polygon boxes", "Mask box",
                                                 "Component boxes", "Convex hulls", "Full mask"))):
        y = 251 + i*42
        n = p["hits"][k]
        text(36, y, label, 16, 700 if k in "VH" else 400)
        rect(225, y-15, 363, 17, "#E4EEEB")
        rect(225, y-15, 363*n/p["n"], 17, teal if k in "VH" else "#558496")
        text(677, y, f"{n:,}", 16, 700, ink, "end")
    for i, (k, label) in enumerate(zip("BRCVS", ("Original box", "Mask box", "Component boxes",
                                                "Convex hulls", "Full SAM mask"))):
        y = 251+i*42
        n = a["hits"][k]
        text(753, y, label)
        text(993, y, n, 17, 700, ink, "end")
        if k != "B":
            delta = n-a["hits"]["B"]
            text(1064, y, f"{delta:+d}" if delta else "0", 16, 700,
                 teal if delta > 0 else (orange if delta < 0 else slate), "end")
    text(753, 456, "Change vs. original box at right", 14, 400, slate)
    rect(36, 497, 1028, 82, "#EBF2F2")
    text(56, 529, "Separate stress test with opposite hand assignments", 17, 700)
    text(56, 557, "All four queries correct out of 40 pairs, using annotated regions.", 16, 400, slate)
    for x, k, label in ((828, "V", "Convex hulls"), (982, "H", "Full mask")):
        text(x, 528, label, 15, 400, slate, "middle")
        text(x, 561, str(q["hits"][k]), 26, 700, teal, "middle")
    return "\n".join(parts + ["</g>", "</svg>", ""])


if __name__ == "__main__":
    a, b, out = map(Path, sys.argv[1:])
    with out.open("x") as f:
        f.write(render(json.loads(a.read_bytes()), json.loads(b.read_bytes())))
