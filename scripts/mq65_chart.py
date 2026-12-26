"""Plot MQ65 accuracy and disagreement at fixed budgets. Usage: mq65_chart.py RESULTS NEW.svg."""
import argparse
import json
from pathlib import Path


def chart(models):
    s = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 900 656" role="img" '
         'font-family="sans-serif" font-size="13" fill="#203344">',
         '<title>MQ65 budget curves on the same 369 MirrorQA training questions</title>',
         '<rect width="900" height="656" fill="#f9faf7"/>']

    def label(x, y, text, anchor="start", size=14, color="#203344"):
        s.append(f'<text x="{x}" y="{y}" fill="{color}" text-anchor="{anchor}" '
                 f'font-size="{size}">{text}</text>')

    colors = dict(T="#006e71", R="#ba5225", C="#65458d", Z="#6a7480")
    label(26, 36, "Should a second view move the markers?", size=24)
    label(26, 63, "369 MirrorQA training questions    /    251 paired candidates    /    F uses 738 inputs")
    for i, (key, name) in enumerate(zip(colors, ["Move, swap by side", "Swap colors", "Move, keep palette", "Random checks"])):
        x = 33+i*210
        color = colors[key]
        s.append(f'<path d="M{x} 94 h26" stroke="{color}" stroke-width="3"/>')
        label(x+35, 98, key+"   "+name, color=color)
    for j, k in enumerate(("q4", "q8")):
        left = 72+426*j
        label(left+165, 137, k.upper().replace("Q", "")+"B", anchor="middle", size=19)
        rows = models[k]["hash"]["rows"]
        for field, ticks, caption in ((0, range(220, 241, 5), "Correct / 369"),
                                      (1, range(0, 41, 10), "Differences from F / 251")):
            base = 333+235*field
            label(left, base-164, caption)
            def pos(x):
                return left+330*(x-487)/251
            def height(v):
                return base-144*(v-ticks[0])/(ticks[-1]-ticks[0])
            for t in ticks:
                y = height(t)
                label(left-10, y+4, t, "end", 12)
                s.append(f'<path d="M{left} {y} h330" stroke="#d3dcdc"/>')
            for x in (487, 519, 550, 613, 738):
                color = "#006e71" if x == 550 else "#203344"
                label(pos(x), base+20, x, "middle", 12, color)
            s.append(f'<path d="M{pos(550)} {base} v-150" stroke="#96aba9" stroke-dasharray="3 3"/>')
            for name in reversed(colors):
                points = []
                for budget in (0, 32, 63, 126, 251):
                    row = rows[name+str(budget)]
                    if row[2] != budget+487 or not ticks[0] <= row[field] <= ticks[-1]:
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
