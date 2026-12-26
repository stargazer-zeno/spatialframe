"""Produce a standalone SVG of the two prespecified question interactions.

python -B scripts/mq54_chart.py RESULTS.json NEW.svg
Reads only aggregate effects. No images, item IDs or network access.
"""
import argparse
import json
from pathlib import Path
import math


def chart(models):
    x = lambda v: 310 + 14*v
    lines = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 810 380" '
             'font-family="sans-serif" fill="#182933" role="img">',
             '<title>Additional accuracy loss under same-part question substitution</title>',
             '<desc>Positive values indicate a larger drop with markers. '
             'All four intervals exclude zero.</desc>' if all(
                 v["subsets"]["all"]["effects"]["interaction_"+k]["ci"][0] > 0
                 for v in models.values() for k in ("H", "E")) else
             '<desc>Positive values indicate a larger drop with markers.</desc>',
             '<rect width="810" height="380" fill="#fafbf9"/>']

    def label(cx, cy, body, size=14, bold=False, anchor="start", color="#182933"):
        weight = 650 if bold else 400
        lines.append(f'<text x="{cx}" y="{cy}" font-size="{size}" text-anchor="{anchor}" '
                     f'fill="{color}" font-weight="{weight}">{body}</text>')
    label(24, 35, "How much more does swapping the question hurt with markers?", 20, True)
    label(24, 59, "MirrorQA training archive   /   609 questions   /   matched changes in percentage points")
    for tick in range(-5, 26, 5):
        color = "#425966" if tick == 0 else "#dae2e5"
        lines.append(f'<path d="M{x(tick)},88 V298" stroke="{color}" stroke-dasharray="3 3"/>')
        label(x(tick), 321, tick, 13, anchor="middle")
    for block, (key, color) in enumerate((("q4", "#006d71"), ("q8", "#853f74"))):
        top = 101+block*109
        label(24, top, ("Qwen3.5-4B", "Qwen3-VL-8B")[block], 16, True, color=color)
        for i, (k, caption) in enumerate((("H", "vs direct answer"), ("E", "vs repeated question"))):
            data = models[key]["subsets"]["all"]["effects"]["interaction_"+k]
            p = data["pp"]
            lo, hi = data["ci"]
            if not (all(map(math.isfinite, (p, lo, hi))) and -5 <= lo <= p <= hi <= 25):
                raise ValueError("check plotting range")
            cy = top+28+i*35
            label(34, cy+5, caption)
            lines.append(f'<path d="M{x(lo)},{cy} H{x(hi)} M{x(lo)},{cy-6} v12 '
                         f'M{x(hi)},{cy-6} v12" stroke="{color}" stroke-width="2.5"/>')
            lines.append(f'<circle cx="{x(p)}" cy="{cy}" r="5" fill="{color}"/>')
            label(792, cy+5, f"{p:+.2f} [{lo:.2f}, {hi:.2f}]", 13, True, "end", color)
    label(24, 357, "95% paired bootstrap intervals, clustered by connected rows and shared donor questions.", 14)
    return "\n".join(lines+["</svg>", ""])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    image = chart(json.loads(args.results.read_bytes())["models"])
    with args.output.open("x") as f:
        f.write(image)
