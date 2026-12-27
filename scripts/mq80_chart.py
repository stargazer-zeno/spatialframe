"""Draw the MQ80 paired effects directly from published aggregate scores.

python3 -BI scripts/mq80_chart.py SCORES_JSON NEW_SVG
"""
from pathlib import Path
import argparse
import json


def run(scores, out):
    rows = json.loads(scores.read_text())
    primary = rows["vs_low"]
    tests = [("Lower in frame", primary["common"]),
             ("One detected person", primary["one"]),
             ("Omit top two templates", primary["rare"]),
             ("Same rows, other columns", rows["controls"]["row"]),
             ("Shift both windows", rows["controls"]["shift"]),
             ("Head direction", rows["extra"]["head"]),
             ("Row-subtracted depth", rows["extra"]["local"])]
    navy, gray, teal, gold = "#112d42", "#526674", "#006e69", "#a5571b"
    content = ['<svg xmlns="http://www.w3.org/2000/svg" width="980" height="644" viewBox="0 0 980 644">',
               '<title>Depth at the two candidates compared with seven controls</title>',
               '<rect width="980" height="644" fill="#f9fbfa"/>',
               '<g font-family="DejaVu Sans, sans-serif">']

    def text(x, y, value, size=16, color=navy, weight=400, anchor="start"):
        content.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" '
                       f'text-anchor="{anchor}" fill="{color}">{value}</text>')

    def line(x1, y1, x2, y2, color, width=1):
        content.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" '
                       f'stroke="{color}" stroke-width="{width}" stroke-linecap="round"/>')

    text(30, 37, "MIRRORQA   /   EXPOSED TRAINING DATA                                  MQ80", 14, teal, 700)
    text(30, 80, "Does depth at the candidate beat image position?", 30, navy, 700)
    a = primary["common"]
    text(30, 115, f'{a["hits"]} vs {a["baseline"]} correct on {a["n"]} questions. '
         f'Only {a["gain"]+a["harm"]} predictions differ.', 19)
    for x, tag in [(30,"CONTROL OR SUBSET"), (301,"N"), (345,"FIX / BREAK"), (490,"DIFFERENCE (PP)"),
                   (791,"95% INTERVAL")]:
        text(x, 163, tag, 14, gray, 700)
    content.append('<rect x="20" y="178" width="940" height="44" rx="7" fill="#e0f2ee"/>')
    line(30, 321, 948, 321, "#ccd6d9")
    axis = lambda v: 562 + 5.28*v
    for j in range(-10, 41, 10):
        line(axis(j), 181, axis(j), 524, "#80939b" if j == 0 else "#d4dfe1")
        text(axis(j), 546, str(j), 13, gray, anchor="middle")
    for j,(tag,v) in enumerate(tests):
        y = 200 + 50*j
        lo, hi = v["ci"]
        color = teal if lo > 0 else gold
        text(30, y+6, tag, weight=700 if j == 0 else 400)
        text(301, y+6, v["n"])
        text(375, y+6, f'{v["gain"]} / {v["harm"]}', anchor="middle")
        line(axis(lo), y, axis(hi), y, color, 3)
        content.append(f'<circle cx="{axis(v["pp"])}" cy="{y}" r="6" fill="{color}"/>')
        text(793, y+6, f'[{lo:+.1f}, {hi:+.1f}]', 16, color, 700)
    text(30, 585, "Positive values favor candidate depth. Each row uses matched questions within its own subset.", 15)
    text(30, 613, "First three rows compare with the lower candidate. Intervals use 10,000 group bootstrap draws.", 15, gray)
    content.append("</g></svg>")
    with out.open("x") as f:
        f.write("\n".join(content)+"\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("scores", "out"):
        cli.add_argument(arg, type=Path)
    run(**vars(cli.parse_args()))
