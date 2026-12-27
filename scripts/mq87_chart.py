"""Render MQ87 matched counts and uncertainty from the public aggregate.

python3 -BI scripts/mq87_chart.py RESULTS_JSON NEW_SVG
"""
import html
import json
from pathlib import Path
import sys


def run(source, out):
    d = json.loads(source.read_text())["models"]
    navy, gray, green, gold = "#132f42", "#496073", "#006c62", "#ae5026"
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="1070" height="650" '
             'viewBox="0 0 1070 650" role="img" aria-labelledby="title desc">',
             '<title id="title">How much does the wrist order matter?</title>',
             '<desc id="desc">Counts per cell and paired differences on 68 HICO training images. '
             'The marker naming advantage does not replicate across backbones.</desc>']

    def box(x, y, w, h, color):
        parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{color}"/>')

    def label(x, y, words, size=15, color=navy, strong=False, anchor="start"):
        wt = 700 if strong else 400
        parts.append(f'<text x="{x}" y="{y}" font-family="DejaVu Sans,sans-serif" font-size="{size}" '
                     f'fill="{color}" font-weight="{wt}" text-anchor="{anchor}">{html.escape(str(words))}</text>')

    box(0, 0, 1070, 650, "#fbfcfa")
    label(30, 33, "SPATIALFRAME   /   MQ87     •     HICO TRAINING IMAGES", 14, green, True)
    label(30, 75, "How much does the wrist order matter?", 31, navy, True)
    label(30, 105, "17 objects × 4 images. Each object appears once per combination of screen position and wrist order.", 16, gray)
    label(30, 153, "Correct per cell  /  17", 17, navy, True)
    label(562, 153, "N minus comparator  /  percentage points", 17, navy, True)
    for j, k in enumerate(("L · r", "L · u", "R · r", "R · u")):
        label(234+66*j, 181, k, 14, gray, True, "middle")

    def pos(x):
        return 727+4.45*x

    for val in (-20, 0, 20, 40, 60):
        box(pos(val), 197, 1.7 if val == 0 else 1, 324, "#7c8a95" if val == 0 else "#dee6e9")
        label(pos(val), 183, str(val), 13, gray, anchor="middle")
    for i, model in enumerate(("q4", "q8")):
        v = d[model]
        for j, (k, name) in enumerate((("F", "Fixed order"), ("E", "Explicit side"),
                                       ("N", "Neutral ID"), ("D", "Direct"))):
            top = 198+169*i+38*j
            label(30, top+22, model[1]+"B" if j == 0 else "", 16, navy, True)
            label(76, top+22, name, 15, navy, k == "N")
            for l, n in enumerate(v["agents"][k]["by_cell"]):
                pale = int(245-115*n/17)
                box(202+66*l, top, 63, 34, f"rgb({pale-25},{pale+10},{pale+5})")
                label(234+66*l, top+23, n, 16, navy, True, "middle")
        for j, k in enumerate(("F", "E", "J", "D")):
            y = 215+169*i+38*j
            z = v["effects"]["N-"+k]
            l, r = map(pos, z["ci"])
            center = pos(z["pp"])
            color = green if z["ci"][0] > 0 else gold
            label(540, y+6, "N − "+k, 15, navy, True)
            box(l, y-1, r-l, 2, color)
            box(l, y-5, 2, 10, color)
            box(r, y-5, 2, 10, color)
            parts.append(f'<circle cx="{center}" cy="{y}" r="5.5" fill="{color}"/>')
            label(1038, y+5, f'{z["pp"]:+.1f}', 14, color, True, "end")
    box(30, 538, 1010, 1, "#c6d3d7")
    label(30, 565, "L/R = action hand in image.   r/u = rare/usual wrist order in historical data.   F = fixed usual order.", 15, gray)
    label(30, 594, "N = neutral IDs with pose.   E = explicit side with pose.   J = elbow matching.   D = direct answer.", 15, gray)
    label(30, 622, "Intervals use 10,000 paired resamples of object names. Orange marks intervals touching or crossing zero.", 15, navy)
    parts.append("</svg>")
    with out.open("x") as f:
        f.write("\n".join(parts)+"\n")


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
