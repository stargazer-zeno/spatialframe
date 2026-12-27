"""Render a part-level gain/loss chart. Usage: mq73_chart.py RESULTS NEW.svg."""
import argparse
import json
from pathlib import Path


def chart(data):
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 820 430" role="img" '
           'font-family="sans-serif" fill="#183047"><title>Blind controller versus swaps</title>',
           '<rect width="820" height="430" fill="#f8fafb"/>']
    def label(x, y, s, size=14, anchor="start", color="#183047"):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" '
                   f'fill="{color}">{s}</text>')
    label(28, 40, "Which answers did the text controller change?", 23)
    label(28, 69, "MirrorQA training questions   /   L versus R   /   extra text inference for L", 15)
    label(336, 105, "New errors", 14, "end", "#943955")
    label(366, 105, "Corrected", 14, color="#086657")
    label(768, 105, "Net", 14, "end")
    active = data["models"]["q4"]["breakdown"]["all"]["live"]
    peak = max(1, max(row[k] for model in data["models"].values()
                     for p, row in model["breakdown"].items() if p in ("hand", "foot", "leg")
                     for k in ("gain", "harm")))
    for i, (part, n) in enumerate((("hand", 240), ("foot", 245), ("leg", 124))):
        y = 140+88*i
        label(28, y+15, f"{part.title()}  ({n})", 16)
        for j, k in enumerate(("q4", "q8")):
            r = data["models"][k]["breakdown"][part]
            h = y+28*j
            label(178, h+5, k[1]+"B")
            for sign, v, col in ((-1, r["harm"], "#943955"), (1, r["gain"], "#086657")):
                w = round(v*112/peak, 2)
                x = 350+min(0, sign*w)
                svg.append(f'<rect x="{x}" y="{h-8}" width="{w}" height="16" fill="{col}"/>')
                label(350+sign*(w+17), h+5, v, 14, "middle", col)
            label(768, h+5, f"{r['gain']-r['harm']:+d}", 15, "end")
    svg.append('<path d="M350 114 V368" stroke="#254458"/>')
    label(28, 402, f"{active} of 609 questions used a measurement. The other {609-active} retained the baseline answer.")
    return "\n".join(svg+["</svg>", ""])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("results", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    with args.output.open("x") as f:
        f.write(chart(json.loads(args.results.read_text())))
