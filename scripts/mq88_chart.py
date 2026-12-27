"""Draw the clip and contour comparisons from MQ88 public aggregates.

python3 -BI scripts/mq88_chart.py SUMMARY SHAPES NEW_SVG
"""
import json
from pathlib import Path
import sys
from xml.sax.saxutils import escape


def render(summary, results):
    groups = summary["groups"]
    group = groups["strict"]
    n = group["pairs"]
    shapes = results["observations"]
    if not n or shapes["HH"]["hits"]["4"] != group["decisions"]["mask"]["four"]:
        raise ValueError("inconsistent sources")
    dark, soft, teal, blue = "#132F44", "#486277", "#007564", "#486D92"
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1040 534" width="1040" height="534">',
           '<title>VISOR training annotations. Opposite hand assignments across two images.</title>']

    def text(x, y, s, size=16, bold=400, color=dark, align="start"):
        svg.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" '
                   f'font-weight="{bold}" text-anchor="{align}">{escape(str(s))}</text>')

    def rect(x, y, w, h, color):
        svg.append(f'<rect x="{x}" y="{y}" width="{w:.2f}" height="{h}" fill="{color}"/>')

    rect(0, 0, 1040, 534, "#FCFCFA")
    svg.append('<g font-family="DejaVu Sans, sans-serif">')
    text(32, 34, "SPATIALFRAME / MQ88    •    VISOR TRAINING ANNOTATIONS", 14, 700, teal)
    text(32, 80, "Can object shape help identify the contacting hand?", 31, 700)
    text(32, 114, "Each pair has two images and the same two object names. The associated hands switch sides.", 17, 400, soft)
    rect(32, 141, 976, 1, "#AAC3C2")
    text(32, 181, "Pairs with distinct clips", 21, 700)
    text(545, 181, f"All four queries correct  /  {n}", 21, 700)
    scale = groups["cross"]["pairs"]
    for i, (k, label) in enumerate([("cross", "Different people"), ("fold", "+ Same fold"),
                                     ("fixed", "+ Same hand and object order"), ("strict", "+ Same nearest hands")]):
        y = 226 + i*53
        count = groups[k]["pairs"]
        text(32, y, label, 15)
        rect(278, y-16, 177, 19, "#E4ECEE")
        rect(278, y-16, 177*count/scale, 19, blue)
        text(497, y, count, 17, 700, blue, "end")
    for i, (k, label) in enumerate([("BB", "Boxes only"), ("HB", "Hand contours"),
                                     ("BH", "Object contours"), ("HH", "Both contours")]):
        y = 226 + i*53
        hits = shapes[k]["hits"]["4"]
        text(545, y, label, 16)
        rect(719, y-16, 242, 19, "#DFEEE9")
        rect(719, y-16, 242*hits/n, 19, teal)
        text(1004, y, hits, 17, 700, teal, "end")
    rect(32, 419, 976, 1, "#AAC3C2")
    text(32, 455, "Pairs in the four held-out folds", 16, 700)
    text(330, 455, "  /  ".join(map(str, group["same_fold_pairs"])), 18, 700, blue)
    text(545, 455, "Same fixed distance rule in all four conditions.", 16, 400, soft)
    text(32, 498, "Privileged masks and box centers. These counts do not measure automatic image understanding.", 16, 400, soft)
    return "\n".join(svg + ["</g>", "</svg>", ""])


if __name__ == "__main__":
    a, b, dest = map(Path, sys.argv[1:])
    with dest.open("x") as f:
        f.write(render(json.loads(a.read_bytes()), json.loads(b.read_bytes())))
