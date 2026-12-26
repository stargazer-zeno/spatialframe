"""Plot MQ64 accuracy and disagreement at fixed budgets. Usage: mq64_chart.py RESULTS NEW.svg."""
import argparse
import json
from pathlib import Path


def chart(models):
    s = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 900 656" role="img" '
         'font-family="sans-serif" font-size="13" fill="#203344">',
         '<title>MQ64 budget curves on the same 240 MirrorQA training questions</title>',
         '<rect width="900" height="656" fill="#f9faf7"/>']

    def label(x, y, text, anchor="start", size=14, color="#203344"):
        s.append(f'<text x="{x}" y="{y}" fill="{color}" text-anchor="{anchor}" '
                 f'font-size="{size}">{text}</text>')

    colors = dict(P="#006e71", R="#ba5225", G="#65458d", Z="#6a7480")
    label(26, 36, "When is a second view worth its cost?", size=24)
    label(26, 63, "240 MirrorQA training questions    /    184 paired candidates    /    F uses 398 inputs")
    for i, (key, name) in enumerate(zip(colors, ["Constrained", "Raw confidence", "Ridge", "Random checks"])):
        x = 33+i*210
        color = colors[key]
        s.append(f'<path d="M{x} 94 h26" stroke="{color}" stroke-width="3"/>')
        label(x+35, 98, key+"   "+name, color=color)
    for j, k in enumerate(("q4", "q8")):
        left = 72+426*j
        label(left+165, 137, k.upper().replace("Q", "")+"B", anchor="middle", size=19)
        rows = models[k]["hash"]["rows"]
        for field, ticks, caption in ((0, range(190, 211, 5), "Correct / 240"),
                                      (1, range(0, 21, 5), "Differences from F / 184")):
            base = 333+235*field
            label(left, base-164, caption)
            def pos(x):
                return left+330*(x-214)/184
            def height(v):
                return base-7.2*(v-ticks[0])
            for t in ticks:
                y = height(t)
                label(left-10, y+4, t, "end", 12)
                s.append(f'<path d="M{left} {y} h330" stroke="#d3dcdc"/>')
            for x in (214, 237, 260, 306, 398):
                color = "#006e71" if x == 260 else "#203344"
                label(pos(x), base+20, x, "middle", 12, color)
            s.append(f'<path d="M{pos(260)} {base} v-150" stroke="#96aba9" stroke-dasharray="3 3"/>')
            for name in reversed(colors):
                points = []
                for budget in (0, 23, 46, 92, 184):
                    row = rows[name+str(budget)]
                    if row[2] != budget+214 or not ticks[0] <= row[field] <= ticks[-1]:
                        raise ValueError("unexpected range")
                    points.append((pos(row[2]), height(row[field])))
                coords = " ".join(f"{x},{y}" for x, y in points)
                s.append(f'<polyline points="{coords}" stroke="{colors[name]}" fill="none" stroke-width="2"/>')
                for x, y in points:
                    s.append(f'<circle cx="{x}" cy="{y}" r="3" fill="{colors[name]}"/>')
    label(450, 624, "Logical visual inputs    /    Dashed line marks the primary budget", "middle")
    return "\n".join(s+["</svg>", ""])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("results", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    with args.out.open("x") as stream:
        stream.write(chart(json.loads(args.results.read_bytes())["models"]))
