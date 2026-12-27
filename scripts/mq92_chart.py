"""Plot paired accuracy differences and held-out learning comparisons for MQ92.

python -BI scripts/mq92_chart.py SUMMARY NEW_SVG
Only the anonymous aggregate is required. No plotting dependencies.
"""
import json
import math
from pathlib import Path
import sys


def chart(data):
    ink, teal, grey, line = "#172f46", "#006e69", "#496481", "#d5e1ed"
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1160" height="750" viewBox="0 0 1160 750" role="img">',
           '<title>MirrorQA train • Does clean regional information help?</title>',
           '<desc>Grouped paired accuracy changes for region assignment and final-answer training.</desc>',
           '<rect width="1160" height="750" fill="#f7f9fb"/>',
           '<g font-family="DejaVu Sans, sans-serif">']

    def label(x, y, s, size=16, fill=ink, weight=400, anchor="start"):
        svg.append(f'<text x="{x}" y="{y}" fill="{fill}" font-size="{size}" font-weight="{weight}"'
                   f' text-anchor="{anchor}">{s}</text>')

    def segment(x, y, end, bottom, color=line, width=1):
        svg.append(f'<path d="M{x} {y} L{end} {bottom}" stroke="{color}" stroke-width="{width}"/>')

    a = data["panels"]["all"]["C_E"]
    g = data["panels"]["pairs"]
    b, t = data["main"]["binding"], data["main"]["shift"]
    fit = data["training"]["paired_ECX_minus"]
    rows = [
        ("Clean regions vs explicit sides", a),
        ("Clean vs marked regions", g["C_R"]),
        ("Clean vs averaged regions", g["C_M"]),
        ("Clean vs swapped regions", g["C_X"]),
        ("Clean vs displaced regions", t["placement"]),
        ("Question × region swap", b["interaction"]),
        ("Question × displacement", t["interaction"]),
        ("Added swap score vs no extra score", fit["EC"]),
        ("Swap vs rotated swap score", fit["ECS"]),
        ("Swap vs marked-region score", fit["ECR"])]
    low = min(-5, 5*math.floor(min(v["ci"][0] for _, v in rows)/5))
    high = max(5, 5*math.ceil(max(v["ci"][1] for _, v in rows)/5))

    def scale(x):
        return 452+411*(x-low)/(high-low)

    label(36, 36, "SPATIALFRAME    /    MQ92      •      MIRRORQA TRAIN      /      INTERNVL3.5-8B", 15, teal, 700)
    label(36, 82, "Do unmarked regions improve the choice of limb?", 33, ink, 700)
    label(36, 117, f'All 609 questions     •     Clean regions    {a["correct"]} correct     /     Explicit sides    '
          f'{a["reference"]} correct     /     Shared fallback    174', 17, grey)
    segment(36, 142, 1124, 142)
    label(36, 177, "FROZEN MODEL", 15, teal, 700)
    label(398, 177, "N", 15, grey, 700, "end")
    label(1124, 177, "Change in percentage points  [95% group interval]", 15, grey, 600, "end")
    label(36, 514, "FOUR-FOLD READOUT", 15, teal, 700)
    for v in range(low, high+1, 5 if high-low <= 35 else 10):
        x = scale(v)
        for top, bottom in [(191, 478), (526, 650)]:
            segment(x, top, x, bottom, "#768ea4" if not v else line, 1.6 if not v else 1)
        label(x, 671, str(v), 14, grey, 400, "middle")
    for i, (name, r) in enumerate(rows):
        y = 208+42*i if i < 7 else 546+42*(i-7)
        color = teal if i in (0, 5, 7) else ink
        label(36, y+6, name, 16, color, 700 if color == teal else 400)
        label(398, y+6, str(r["n"]), 16, grey, 400, "end")
        l, h = r["ci"]
        segment(scale(l), y, scale(h), y, color, 3)
        svg.append(f'<circle cx="{scale(r["pp"])}" cy="{y}" r="5.5" fill="{color}"/>')
        label(1124, y+6, f'{r["pp"]:+.2f}   [{l:.2f}, {h:.2f}]', 16, color, 600, "end")
    segment(36, 690, 1124, 690)
    label(36, 722, "Interactions subtract the effect on mismatched questions. All scores use the original training answers.", 16, grey)
    return "\n".join(svg+["</g></svg>"])


if __name__ == "__main__":
    src, dst = map(Path, sys.argv[1:])
    with dst.open("x") as fp:
        print(chart(json.loads(src.read_bytes())), file=fp)
