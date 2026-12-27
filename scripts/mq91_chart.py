"""Plot the full training panel and cross-model question-by-position effects.

python -BI scripts/mq91_chart.py SUMMARY NEW_SVG
Reads only the MQ91 public aggregate. No images or prediction records needed.
"""
import json
import math
from pathlib import Path
import sys


def chart(data):
    navy, teal, grey = "#1c3455", "#047673", "#566981"
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1160" height="700" viewBox="0 0 1160 700" role="img">',
           '<title>MirrorQA training probe with InternVL3.5-8B</title>',
           '<desc>Direct and marker scores, and the interaction between question and ring position.</desc>',
           '<rect width="1160" height="700" fill="#f7f9fb"/>',
           '<g font-family="DejaVu Sans, sans-serif">']

    def label(x, y, text, size=16, fill=navy, weight=400, anchor="start"):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}"'
                   f' text-anchor="{anchor}" fill="{fill}">{text}</text>')

    def line(x, y, u, v, stroke="#ccd7e4", width=1):
        svg.append(f'<path d="M{x} {y}L{u} {v}" stroke="{stroke}" stroke-width="{width}"/>')

    label(36, 39, "SPATIALFRAME   /   MQ91     •     MIRRORQA TRAIN     /     INTERNVL3.5-8B", 15, teal, 700)
    label(36, 87, "Does the question matter more at the right location?", 34, navy, 700)
    line(36, 116, 1124, 116)
    line(433, 143, 433, 565)
    label(36, 158, "All 609 questions", 22, navy, 700)
    label(36, 188, "Correct answers with fixed fallback", 16, grey)
    arms = data["panels"]["all"]
    direct = arms["L_D"]["reference"]
    for j, (name, value) in enumerate([("Direct", direct),
                                      ("Anonymous", arms["L_D"]["correct"]),
                                      ("Body sides", arms["E_D"]["correct"]),
                                      ("Neutral IDs", arms["N_D"]["correct"])]):
        y = 235+j*77
        color = teal if j == 1 else navy
        label(36, y, name, 18, color, 700 if j == 1 else 400)
        label(390, y, f"{value}   ({value/609:.1%})", 17, color, 600, "end")
        svg.append(f'<rect x="36" y="{y+13}" width="354" height="10" rx="4" fill="#e1e8f1"/>')
        svg.append(f'<rect x="36" y="{y+13}" width="{354*value/609}" height="10" rx="4" fill="{color}"/>')
    label(36, 538, "174 questions share the direct fallback.", 15, grey)
    label(467, 158, "Placement gain on original vs mismatched text", 21, navy, 700)
    label(467, 188, "Difference in percentage points, paired 95% group intervals", 16, grey)
    estimates = [("Anonymous", data["primary"]["L"]["interaction"]),
                 ("Body sides", data["primary"]["E"]["interaction"])]
    estimates += [(name, data["identical"][k]["interaction"]) for name, k in
                  [("Qwen3.5-4B", "q4"), ("Qwen3-VL-8B", "q8"), ("InternVL3.5-8B", "internvl")]]
    low = min(-5, 5*math.floor(min(r["ci"][0] for _, r in estimates)/5))
    high = max(10, 5*math.ceil(max(r["ci"][1] for _, r in estimates)/5))
    def scale(v):
        return 644+296*(v-low)/(high-low)
    label(467, 229, "PRIMARY   /   399 QUESTIONS", 14, teal, 700)
    label(467, 373, "IDENTICAL DONORS   /   394 QUESTIONS   /   ANONYMOUS", 14, teal, 700)
    for v in range(low, high+1, 5 if high-low <= 35 else 10):
        u = scale(v)
        for a, b in ((244, 339), (387, 544)):
            line(u, a, u, b, "#6f829b" if v == 0 else "#d9e2eb")
        label(u, 565, str(v), 13, grey, 400, "middle")
    for i, ((name, r), y) in enumerate(zip(estimates, (269, 321, 414, 466, 518))):
        color = teal if i in (0, 4) else navy
        label(467, y+6, name, 16, color, 700 if i in (0, 4) else 400)
        a, b = r["ci"]
        line(scale(a), y, scale(b), y, color, 2.5)
        svg.append(f'<circle cx="{scale(r["pp"])}" cy="{y}" r="5.5" fill="{color}"/>')
        label(1124, y+5, f'{r["pp"]:+.1f} [{a:.1f}, {b:.1f}]', 15, color, 600, "end")
    line(36, 599, 1124, 599)
    q, w, qm, wm = data["primary"]["L"]["correct"]
    s = f"Anonymous markers   /   original question   {q} vs {qm} moved      •      mismatched question   {w} vs {wm} moved"
    label(36, 636, s, 17, navy, 700)
    label(36, 669, "The original answer is held fixed. Mismatched text probes sensitivity and has no new answer label.", 16, grey)
    return "\n".join(svg+["</g></svg>"])


if __name__ == "__main__":
    src, dst = map(Path, sys.argv[1:])
    with dst.open("x") as f:
        print(chart(json.loads(src.read_bytes())), file=f)
