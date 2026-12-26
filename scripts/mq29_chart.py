"""Draw the two-input MQ29 paired effects and order contributions.

Usage: python -B scripts/mq29_chart.py score.json NEW.svg. Uses public
aggregate statistics and no individual responses.
"""
import json
from html import escape
from pathlib import Path
import sys


def render(d):
    out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1080 650" role="img">',
           '<title>MirrorQA hand questions under a two-image budget</title>',
           '<desc>Intervals include zero against the stronger two-marker baseline. '
           'Compared with a fixed hand order, most gains arise on 26 unusual layouts.</desc>',
           '<rect width="1080" height="650" fill="#fafbfc"/>',
           '<g font-family="DejaVu Sans, sans-serif" fill="#162438">']

    def text(x, y, value, size=15, weight=400, anchor="start", color="#162438"):
        out.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{weight}" '
                   f'text-anchor="{anchor}">{escape(str(value))}</text>')

    def line(x, y, stop, y2, color, width=1):
        out.append(f'<path d="M{x} {y} L{stop} {y2}" fill="none" '
                   f'stroke="{color}" stroke-width="{width}" stroke-linecap="round"/>')

    colors = ("#006857", "#754397")
    text(34, 40, "MirrorQA   /   Which hand is doing the action?", 25, 700)
    text(34, 68, "240 training questions    ·    2 visual inputs each    ·    4 option and color assignments averaged", 16)
    text(34, 112, "Original + marked image, compared with", 17, 700)
    text(1045, 112, "Percentage points, 95% interval", 16, 700, "end")
    scale = lambda x: 485+29*x
    for tick in range(-2, 11, 2):
        x = scale(tick)
        line(x, 136, x, 403, "#8399ae" if tick == 0 else "#dbe2e8", 2 if tick == 0 else 1)
        text(x, 128, str(tick), 13, 400, "middle")
    rows = (("S", "Original image, both option orders"),
            ("SA", "Original pair, matched pixel limits"),
            ("B", "Marked image, both color orders"),
            ("BBh", "Both colors + pose, calibrated"),
            ("fixed", "Same inputs, fixed hand order"))
    for j, (arm, label) in enumerate(rows):
        y = 153+j*54
        text(34, y+13, label, 16)
        for i, key in enumerate(("q4", "q8")):
            v = d["models"][key]["pairs"]["M_vs_"+arm]
            lo, hi = v["ci_pp"]
            delta = v["delta_pp"]
            ypos = y+i*19
            line(scale(lo), ypos, scale(hi), ypos, colors[i], 3)
            out.append(f'<circle cx="{scale(delta)}" cy="{ypos}" r="5" fill="{colors[i]}"/>')
            text(808, ypos+5, key[1]+"B", 14, 700, "start", colors[i])
            text(1045, ypos+5, f"{delta:+.2f}   [{lo:+.2f}, {hi:+.2f}]", 15, 400, "end")
    line(34, 426, 1045, 426, "#ccd6de")
    text(34, 461, "Where did the gain over fixed hand order come from?", 20, 700)
    text(34, 488, "Net correct answers, split by the estimated position of the person’s right hand", 15)
    for j, (group, label) in enumerate([("rare", "Screen right   /   26"), ("usual", "Screen left   /   158")]):
        y = 520+j*45
        text(34, y+12, label, 16, 600)
        line(342, y-10, 342, y+26, "#8399ae", 2)
        for i, key in enumerate(("q4", "q8")):
            v = d["models"][key]["pairs"]["M_vs_fixed"]["by_order"][group]
            net = v["gains"]-v["losses"]
            ypos = y+i*17
            end = 342+62*net
            line(342, ypos, end, ypos, colors[i], 9)
            text(1018, ypos+5, f"{key[1]}B   {net:+.2f}", 15, 600, "end", colors[i])
    text(34, 626, "56 fallback rows are unchanged. Intervals use 10,000 prompt-cluster draws. Pose computation is additional.", 15)
    return "\n".join(out+["</g></svg>", ""])


if __name__ == "__main__":
    source, target = map(Path, sys.argv[1:])
    with target.open("x") as stream:
        stream.write(render(json.loads(source.read_bytes())))
