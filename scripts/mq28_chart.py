"""Render the MQ28 error counts and paired intervals from public aggregates.

Usage: python -B scripts/mq28_chart.py score.json NEW.svg. No private inputs.
"""
import json
import sys
from html import escape
from pathlib import Path


def render(d):
    out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1020 570" role="img">',
           '<title>MirrorQA hand questions · held-fold training diagnostics</title>',
           '<desc>Stable errors among 184 covered rows and paired percentage-point '
           'changes on 240 training questions. Dots show estimates and bars 95% intervals.</desc>',
           '<rect width="1020" height="570" fill="#fafafb"/>',
           '<g font-family="DejaVu Sans, sans-serif" fill="#162438">']

    def text(x, y, value, size=15, weight=400, anchor="start"):
        out.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" '
                   f'text-anchor="{anchor}">{escape(str(value))}</text>')

    def line(x, y, stop, y2, color, width=1):
        out.append(f'<path d="M{x} {y} L{stop} {y2}" fill="none" '
                   f'stroke="{color}" stroke-width="{width}" stroke-linecap="round"/>')

    text(32, 39, "MirrorQA   /   Would a different answer order expose the error?", 23, 700)
    text(32, 65, "S = supervised original image     A = native original image     B = marked hands + pose", 15)
    colors = ("#14695f", "#824495")
    for i, key in enumerate(("q4", "q8")):
        r = d["models"][key]["common"]["SB"]["diagnostic"]["all"]
        stable = r["stable"]["wrong"]
        total = stable+r["unstable"]["wrong"]+r["unstable"]["ties"]
        x = 32+i*495
        text(x, 103, key[1]+"B", 19, 700)
        text(x+53, 103, f"{stable} of {total} errors on S persisted across orders", 15)
        line(x+5, 126, x+435, 126, "#dde3e8", 13)
        if total:
            line(x+5, 126, x+5+430*stable/total, 126, colors[i], 13)
    text(32, 160, "Top panel only · 184 questions with two hand candidates", 14)
    text(32, 209, "Change in correct answers on 240 questions", 19, 700)
    text(984, 209, "Percentage points, 95% interval", 15, 400, "end")
    scale = lambda x: 482+20*x
    for tick in range(-4, 11, 2):
        x = scale(tick)
        line(x, 234, x, 499, "#899aac" if tick == 0 else "#d9dee5")
        text(x, 227, str(tick), 12, 400, "middle")
    labels = ("Select 46 vs. lowest confidence", "Select 46 vs. confidence + pose",
              "Simple S + B vs. S alone", "Extended S + B vs. simple S + B",
              "Extended S + B vs. extended S + A")
    for j, label in enumerate(labels):
        y = 256+j*54
        text(32, y+8, label, 15)
        for i, key in enumerate(("q4", "q8")):
            v = d["models"][key]
            r = v["common"]["SB"]["vs"]
            s = v["fusion"]
            val = (r["fixed_main_vs_fixed_low"], r["fixed_main_vs_fixed_pose"],
                   s["arms"]["SB_plain"], s["vs"]["SB_plain"], s["vs"]["SA_extended"])[j]
            lo, hi = val["ci_pp"]
            delta = val["delta_pp"]
            ypos = y+19*i-5
            line(scale(lo), ypos, scale(hi), ypos, colors[i], 3)
            out.append(f'<circle cx="{scale(delta)}" cy="{ypos}" r="5" fill="{colors[i]}"/>')
            text(727, ypos+5, key[1]+"B", 14, 700)
            text(984, ypos+5, f"{delta:+.2f}   [{lo:+.2f}, {hi:+.2f}]", 15, 400, "end")
    text(32, 532, "Visual inputs per 240 questions    /    S alone 480    ·    Select 46  572    ·    Full fusion 848", 15)
    text(32, 555, "10,000 prompt-cluster draws. Training data reused across studies. Pose and latency are extra.", 14)
    return "\n".join(out+["</g></svg>", ""])


if __name__ == "__main__":
    source, target = map(Path, sys.argv[1:])
    with target.open("x") as stream:
        stream.write(render(json.loads(source.read_bytes())))
