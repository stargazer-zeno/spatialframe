"""Render the MQ93 full-panel comparisons and subset changes from public aggregates.

python -BI scripts/mq93_chart.py SUMMARY NEW_SVG
No private records or plotting dependencies are needed.
"""
from pathlib import Path
import json
import math
import sys


def chart(data):
    ink, grey, teal, amber = "#183351", "#516782", "#006D66", "#9d4714"
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1160" height="750" viewBox="0 0 1160 750" role="img">',
           '<title>Question-conditioned geometry on MirrorQA training data</title>',
           '<desc>Paired effects against hand-coded rules and shuffled questions plus limb results.</desc>',
           '<rect width="1160" height="750" fill="#f7f9fb"/>',
           '<g font-family="DejaVu Sans, sans-serif">']

    def label(x, y, s, size=16, color=ink, weight=400, anchor="start"):
        svg.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" font-weight="{weight}"'
                   f' text-anchor="{anchor}">{s}</text>')

    def rule(x, y, u, v, color="#c5d6e8", w=1):
        svg.append(f'<path d="M{x} {y}L{u} {v}" stroke="{color}" stroke-width="{w}"/>')

    label(36, 38, "SPATIALFRAME     /     MQ93        •        MIRRORQA TRAIN      /      609 QUESTIONS", 15, teal, 700)
    label(36, 86, "Can the question guide geometry better than fixed rules?", 31, ink, 700)
    label(36, 119, "Four held-out folds    •    435 paired limbs    •    Same 174 fallback decisions    •    1,026 visual inputs per model", 16, grey)
    rule(36, 144, 1124, 144)
    label(36, 179, "QUESTION × GEOMETRY  minus comparator", 16, ink, 700)
    label(1124, 179, "Percentage points  [95% paired group interval]", 16, grey, 600, "end")
    models = [data["models"][k] for k in ("q4", "q8")]
    labels = ["Qwen3.5-4B", "Qwen3-VL-8B"]
    rows = [(labels[i], name, m["I_minus"]["all"][k]) for i, m in enumerate(models)
            for k, name in (("M", "Hand-coded rules"), ("S", "Shuffled question"), ("R", "Marker agent"))]
    lo = min(-2, 2*math.floor(min(r["ci"][0] for _, _, r in rows)/2))
    hi = max(2, 2*math.ceil(max(r["ci"][1] for _, _, r in rows)/2))

    def pos(x):
        return 409+438*(x-lo)/(hi-lo)

    for x in range(lo, hi+1, 2 if hi-lo <= 18 else 4):
        u = pos(x)
        rule(u, 197, u, 435, "#7287a0" if x == 0 else "#d4e1ef", 1.7 if x == 0 else 1)
        label(u, 457, str(x), 14, grey, 400, "middle")
    for j, (name, alt, v) in enumerate(rows):
        y = 214+39*j+10*(j//3)
        color = teal if j < 3 else ink
        if j % 3 == 0:
            label(36, y+6, name, 17, color, 700)
        label(200, y+6, alt, 16, ink)
        a, b = v["ci"]
        rule(pos(a), y, pos(b), y, color, 3)
        svg.append(f'<circle cx="{pos(v["pp"])}" cy="{y}" r="5.5" fill="{color}"/>')
        label(1124, y+6, f'{v["pp"]:+.2f}   [{a:.2f}, {b:.2f}]', 17, color, 600, "end")
    rule(36, 480, 1124, 480)
    label(36, 518, "Net correct answers vs hand-coded rules", 20, ink, 700)
    keys = ["all", "hand", "foot", "leg", "frequent", "rest"]
    names = ["All", "Hand", "Foot", "Leg", "Lift or heel", "Other"]
    for i, (k, name) in enumerate(zip(keys, names)):
        x = 287+147*i
        n = models[0]["panels"][k]["n"]
        label(x, 557, f"{name}  ({n})", 15, grey, 600, "middle")
        for j, m in enumerate(models):
            change = m["I_minus"][k]["M"]["net"]
            bg = "#d8eee9" if change > 0 else ("#fbe8d9" if change < 0 else "#eaeff5")
            color = teal if change > 0 else (amber if change < 0 else ink)
            y = 570+46*j
            svg.append(f'<rect x="{x-70}" y="{y}" width="140" height="40" rx="3" fill="{bg}"/>')
            label(x, y+26, f"{change:+d}" if change else "0", 18, color, 700, "middle")
    for j, name in enumerate(labels):
        label(36, 596+46*j, name, 17, ink, 700)
    label(36, 695, "Lift or heel and Other are evaluation subsets of the same predictions. Both were present during fitting.", 16, grey)
    label(36, 724, "The two models share the photographs and pose measurements. Intervals describe these fixed predictions.", 16, grey)
    return "\n".join(svg+["</g></svg>"])


if __name__ == "__main__":
    src, dst = map(Path, sys.argv[1:])
    with dst.open("x") as stream:
        print(chart(json.loads(src.read_bytes())), file=stream)
