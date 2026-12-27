"""Draw the primary MQ90 headroom and paired-effect chart from two summaries.

python -BI scripts/mq90_chart.py SUMMARY AUTO OUTPUT_SVG
"""
import json
from pathlib import Path
import sys


def chart(priv, auto):
    q = priv["panels"]["transfer"]["models"]
    x = auto["panels"]["transfer"]
    f = x["flags"]
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="610" viewBox="0 0 1100 610" role="img">',
           '<title>Holding-hand answers on 242 HICO training photos</title>',
           '<desc>Most photos have detections, but changing the highest-ranked object can recover only five answers.</desc>',
           '<g font-family="DejaVu Sans, sans-serif">',
           '<rect width="1100" height="610" fill="#f6f8fb"/>']
    def label(u, v, s, px=16, color="#20304b", weight=400, anchor="start"):
        svg.append(f'<text x="{u}" y="{v}" font-size="{px}" fill="{color}" font-weight="{weight}"'
                   f' text-anchor="{anchor}">{s}</text>')

    def line(a, b, c, d, color, width=1):
        svg.append(f'<path d="M{a} {b} L{c} {d}" stroke="{color}" stroke-width="{width}"/>')

    navy, green, rust, grey = "#1e344e", "#007772", "#b14a32", "#576880"
    label(34, 38, "SPATIALFRAME    /    MQ90     •     HICO TRAIN     /     TRANSFER NOUNS", 14, green, 700)
    label(34, 82, "How much can choosing a different object fix?", 33, navy, 700)
    line(34, 108, 1066, 108, "#c9d3e0")
    label(34, 151, "Available choices", 21, navy, 700)
    label(34, 178, "Photos at each step", 15, grey)
    upper = x["models"]["q4"]["upper"]["rerank"]["n"]
    stages = [(x["n"], "All photos"), (f["pair"], "Two eligible wrists"),
              (f["pair_multiple"], "Multiple detections too"),
              (f["pair_split"], "Opposite hand votes"), (upper, "Top vote wrong")]
    for i, (n, name) in enumerate(stages):
        y = 214+59*i
        color = rust if i == 4 else green
        label(34, y, name, 16)
        label(341, y, str(n), 17, color, 700, "end")
        svg.append(f'<rect x="34" y="{y+10}" width="307" height="8" rx="4" fill="#e1e8ef"/>')
        svg.append(f'<rect x="34" y="{y+10}" width="{307*n/x["n"]:.2f}" height="8" rx="3" fill="{color}"/>')
    line(383, 140, 383, 486, "#c9d3e0")
    label(418, 151, "Change against the frozen agent", 21, navy, 700)
    label(418, 178, "Percentage points, paired 95% intervals by noun", 15, grey)
    scale = lambda v: 823 + 14*v
    for t in [-10, -5, 0, 5, 10]:
        u = scale(t)
        line(u, 205, u, 457, "#7e8fa5" if t == 0 else "#dae2ed")
        label(u, 481, str(t), 14, grey, anchor="middle")
    for j, (ab, name) in enumerate([("TL", "Given target"), ("SL", "Top score"),
                                    ("PL", "Near person"), ("UL", "Unanimous")]):
        y = 228 + j*64
        label(418, y+6, name, 16)
        for i, (m, color) in enumerate([("q4", navy), ("q8", green)]):
            z = y-10+22*i
            v = (q if ab == "TL" else x["models"])[m]["full"][ab]
            low, high = v["interval"]
            label(570, z+5, m[-1]+"B", 14, color, 700)
            line(scale(low), z, scale(high), z, color, 2)
            svg.append(f'<circle cx="{scale(v["pp"])}" cy="{z}" r="5" fill="{color}"/>')
            label(1058, z+5, f'{v["pp"]:+.2f}', 14, color, 700, "end")
    line(34, 511, 1066, 511, "#c9d3e0")
    label(34, 548, "Five recoverable top votes are shared by both backbones. Perfect reranking only ties the 4B agent.", 17, navy, 700)
    label(34, 579, "Same automatic wrists and fallbacks throughout. Given target uses privileged interaction boxes.", 16, grey)
    return "\n".join(svg+["</g></svg>"])


if __name__ == "__main__":
    p, a, dst = map(Path, sys.argv[1:])
    with dst.open("x") as f:
        print(chart(json.loads(p.read_bytes()), json.loads(a.read_bytes())), file=f)
