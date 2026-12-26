"""Render an aggregate-only MQ63 interval plot. Usage: mq63_chart.py RESULTS NEW.svg."""
import argparse
import json
import math
from pathlib import Path


def chart(models):
    metrics = (("T", "Paired reflection  /  primary"),
               ("V", "Complementary assignment"),
               ("L", "Red on screen left"),
               ("U", "Blue on screen left"),
               ("R", "Reflected image only"),
               ("C", "Same color on the same hand"),
               ("E", "Four-view average"))
    groups = [models[k] for k in ("q4", "q8")]
    require_range = [-v for group in groups for k, _ in metrics
                     for v in group["baseline_minus"][k]["ci"]]
    low = min(-5, 5*math.floor(min(require_range)/5))
    high = max(5, 5*math.ceil(max(require_range)/5))
    x = lambda v: 295 + (v-low)*340/(high-low)
    s = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 878 606" role="img" '
         'font-family="sans-serif" fill="#233449">',
         '<title>MQ63 paired accuracy differences on the 240 MirrorQA training questions</title>',
         '<rect width="878" height="606" fill="#fafaf7"/>']

    def label(px, py, name, size=14, color="#233449", align="start"):
        s.append(f'<text x="{px}" y="{py}" font-size="{size}" text-anchor="{align}" '
                 f'fill="{color}">{name}</text>')
    label(22, 34, "MirrorQA   /   Does reflection improve on swapping colors alone?", 22)
    colors = ("#106D69", "#744292")
    label(22, 62, "240 training questions   |   Paired differences in percentage points")
    label(653, 62, "●  4B", 15, colors[0])
    label(739, 62, "●  8B", 15, colors[1])
    step = 5 if high-low >= 20 else 2
    for n in range(step*math.ceil(low/step), high+1, step):
        c = "#36526d" if n == 0 else "#d6dfdf"
        s.append(f'<path d="M{x(n)},83 V534" stroke="{c}" stroke-dasharray="3 3"/>')
        label(x(n), 556, n, align="middle")
    for i, (k, caption) in enumerate(metrics):
        y = 112+i*65
        label(22, y+5, caption)
        for j, g in enumerate(groups):
            dy = y-10+j*20
            e = g["baseline_minus"][k]
            l, r = [-v for v in reversed(e["ci"])]
            p = -e["pp"]
            s.append(f'<path d="M{x(l)},{dy} H{x(r)}" stroke="{colors[j]}" stroke-width="3"/>')
            s.append(f'<circle cx="{x(p)}" cy="{dy}" r="5" fill="{colors[j]}"/>')
            label(853, dy+5, f"{p:+.2f}  [{l:.2f}, {r:.2f}]", 13, colors[j], "end")
    label(22, 588, "95% paired intervals resample 199 linked question groups. Positive favors the row over F.")
    return "\n".join(s+["</svg>", ""])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    svg = chart(json.loads(args.results.read_bytes())["models"])
    with args.output.open("x") as f:
        f.write(svg)
