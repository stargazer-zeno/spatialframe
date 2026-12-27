"""Produce a vector explanation of the MQ76 diagnostic from two aggregates.

python3 -BI scripts/mq76_chart.py SUMMARY_JSON FOLLOWUP_JSON NEW_SVG
"""
import json
from pathlib import Path
import sys


def chart(summary, audit):
    p = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 620" role="img">',
         '<title>What changes the contact decision?</title>',
         '<desc>Replacing the object shape restores four decisions. Review flags six errors, '
         'but the trained replacement fixes just one.</desc>',
         '<rect width="960" height="620" fill="#f7fafc"/>',
         '<g font-family="DejaVu Sans, sans-serif" fill="#132f42">']

    def text(x, y, msg, size=15, weight=400, anchor="start"):
        p.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" '
                 f'text-anchor="{anchor}">{msg}</text>')

    def box(x, y, w, h, color):
        p.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="3" fill="{color}"/>')

    text(32, 43, "Which evidence changes the answer?", 26, 700)
    text(32, 73, "VISOR training pilot     /     27 frames     /     42 queries     /     supplied hand and object boxes")
    text(32, 116, "A    Forced answers", 19, 700)
    text(32, 145, "Hand shape", 14, 600)
    text(200, 145, "Object shape", 14, 600)
    text(371, 145, "One tile per query, sorted by outcome", 14, 600)
    items = [("BB", "Box", "Box"), ("RR", "SAM rectangle", "SAM rectangle"),
             ("SS", "SAM", "SAM"), ("HS", "Reference", "SAM"),
             ("SH", "SAM", "Reference"), ("HH", "Reference", "Reference")]
    for i, (k, hand, obj) in enumerate(items):
        y = 174 + 30 * i
        n = summary["counts"][k]["correct"]
        text(32, y, hand)
        text(200, y, obj)
        for j in range(42):
            box(371 + j * 11, y - 13, 9, 15, "#167665" if j < n else "#c54e34")
        text(922, y, f"{n} / 42", 15, 600, "end")
    text(32, 375, "B    Errors identified with 11 reviews", 19, 700)
    s = audit["reviews"]["shape"]
    c = s["expected_found"]
    for i, (label, n) in enumerate([("Shape stability", summary["review"]["shape"]["found"]),
                                   ("Zero or two hands near object", c["support"]),
                                   ("Interval clearance", c["clearance"]),
                                   ("Contact fraction gap", c["gap"]),
                                   ("Minimum SAM confidence", c["confidence"])]):
        y = 404 + 29 * i
        text(32, y, label)
        box(371, y - 13, n * 76, 14, "#23577b" if i else "#167665")
        text(922, y, f"{n:g} / 6", 15, 600, "end")
    text(32, 560, f'On the 11 flagged queries, the frozen logistic head corrected {s["trained"]["gain"]} '
                  f'error. A reference object contour corrected {s["human_object"]["gain"]}.', 15, 600)
    text(32, 590, "Reference contours are privileged evidence. These are diagnostic counts on previously seen images.", 14)
    return "\n".join(p + ["</g></svg>"]) + "\n"


if __name__ == "__main__":
    a, b, out = map(Path, sys.argv[1:])
    with out.open("x") as fp:
        fp.write(chart(json.loads(a.read_bytes()), json.loads(b.read_bytes())))
