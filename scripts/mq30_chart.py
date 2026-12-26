"""Render the training-only MQ30 transfer and switch counts.

Usage: python -B scripts/mq30_chart.py score.json NEW.svg.
Reads public group totals. No image or row-level data are needed.
"""
from html import escape
import json
from pathlib import Path
import sys


def render(data):
    out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1080 650" role="img">',
           '<title>MirrorQA: hand-only supervision across body parts</title>',
           '<desc>Compared to the native model, the hand readout changes answers less '
           'across orders but does not improve lower-limb accuracy.</desc>',
           '<rect width="1080" height="650" fill="#fafbfc"/>',
           '<g font-family="DejaVu Sans, sans-serif" fill="#14253d">']

    def text(x, y, value, size=15, weight=400, anchor="start", color="#14253d"):
        out.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{weight}" '
                   f'text-anchor="{anchor}">{escape(str(value))}</text>')

    def line(x, y, stop, y2, color, width=1):
        out.append(f'<path d="M{x} {y} L{stop} {y2}" fill="none" '
                   f'stroke="{color}" stroke-width="{width}" stroke-linecap="round"/>')

    text(34, 42, "MirrorQA   /   Does the hand readout transfer?", 26, 700)
    text(34, 71, "Change in accuracy relative to native answers, using the same two option orders", 16)
    text(34, 114, "Body part", 15, 700)
    text(1046, 114, "Percentage points, 95% interval", 15, 700, "end")
    scale = lambda x: 457+12.6*x
    for tick in range(-20, 21, 5):
        x = scale(tick)
        line(x, 123, x, 355, "#73889b" if tick == 0 else "#d8e1e7", 2 if tick == 0 else 1)
        text(x, 114, str(tick), 13, 400, "middle")
    colors = ("#006857", "#754397")
    for j, label in enumerate(("hand", "foot", "leg", "lower")):
        y = 142+j*59
        row = data["models"]["q4"]["parts"][label]
        text(34, y+16, ("Hand", "Foot", "Leg", "Foot + leg")[j]+"  /  "+str(row["n"]), 16, 600)
        for i, key in enumerate(("q4", "q8")):
            r = data["models"][key]["parts"][label]["H_vs"]["native"]
            lo, hi = r["ci_pp"]
            delta = r["delta_pp"]
            ypos = y+22*i
            line(scale(lo), ypos, scale(hi), ypos, colors[i], 3)
            out.append(f'<circle cx="{scale(delta)}" cy="{ypos}" r="5" fill="{colors[i]}"/>')
            text(776, ypos+5, key[1]+"B", 15, 700, "start", colors[i])
            text(1046, ypos+5, f"{delta:+.2f}   [{lo:+.2f}, {hi:+.2f}]", 16, 400, "end")
    line(34, 378, 1046, 378, "#d1dae1")
    text(34, 416, "369 lower-limb questions    /    Stability and accuracy are different", 20, 700)
    for j, (field, title) in enumerate((("changed", "Answer changed across orders"),
                                       ("correct", "Correct after averaging scores"))):
        x = 34+j*530
        text(x, 459, title, 17, 600)
        for i, key in enumerate(("q4", "q8")):
            y = 496+i*58
            r = data["models"][key]["parts"]["lower"]["arms"]
            n, h = r["native"][field], r["H"][field]
            text(x, y+13, key[1]+"B", 15, 700)
            for dy, v, color in ((0, n, "#aebfcb"), (15, h, colors[i])):
                line(x+50, y+dy, x+50+v*.78, y+dy, color, 9)
            text(x+475, y+13, f"{n} → {h}", 17, 600, "end")
    text(34, 618, "Gray = native. Color = trained on other folds of hand questions only. Training data, no marked foot or leg images.", 14)
    return "\n".join(out+["</g></svg>", ""])


if __name__ == "__main__":
    source, target = map(Path, sys.argv[1:])
    with target.open("x") as stream:
        stream.write(render(json.loads(source.read_bytes())))
