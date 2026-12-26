"""Render the MQ24 paired intervals and four-cell net changes from summaries.

Usage: python -B scripts/mq24_chart.py SCORE.json GRID.json NEW.svg.
The SVG needs no plotting package, external images or scripts.
"""
import json
from pathlib import Path
import sys


def chart(score, grid):
    s = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 870 484" role="img" aria-labelledby="t d">',
         '<title id="t">Does geometry help choose the holding hand?</title>',
         '<desc id="d">Gains over hand centroid are uncertain. Net wins over nearest wrist concentrate in the right anatomical hand at screen left.</desc>',
         '<rect width="870" height="484" fill="#f7fafb"/>',
         '<g font-family="system-ui, sans-serif" fill="#1e364e">']

    def text(x, y, msg, size=14, extra=""):
        s.append(f'<text x="{x}" y="{y}" font-size="{size}" {extra}>{msg}</text>')

    def coord(v):
        return 400+44*v

    text(25, 34, "Which hand holds the object?", 23, 'font-weight="bold"')
    text(25, 60, "A   Full model minus each control, percentage points   ·   52 held-out nouns, equal weight")
    for tick in range(-4, 7, 2):
        color = "#3b536c" if tick == 0 else "#d7e1e6"
        s.append(f'<path d="M{coord(tick)} 76v141" stroke="{color}"/>')
        text(coord(tick), 234, tick, 12, 'text-anchor="middle"')
    s.append(f'<path d="M{coord(3)} 76v141" stroke="#bf7423" stroke-dasharray="5,4"/>')
    text(coord(3), 234, "+3", 12, 'text-anchor="middle" fill="#945317"')
    for i, (key, name) in enumerate([("rect_center", "Wrist to rectangle"), ("W", "Learned wrist"),
                                     ("center", "Wrist to center"), ("mean_hand", "Hand centroid")]):
        y = 95+i*35
        d = score["main"]["versus"][key]
        v, (a, b) = d["macro_pp"], d["noun"]["ci"]
        tone = "#006c68" if a > 0 and v >= 3 else "#824a2c"
        text(25, y+4, name)
        s.append(f'<path d="M{coord(a):.2f} {y}H{coord(b):.2f}" stroke="{tone}" stroke-width="3"/>')
        s.append(f'<circle cx="{coord(v):.2f}" cy="{y}" r="5.2" fill="{tone}"/>')
        text(678, y+4, f"{v:+.2f}  [{a:.2f}, {b:.2f}]", 13)
    text(25, 267, "B   Net correct selections per group   ·   all 2,882 interactions, descriptive counts")
    for i, (key, label) in enumerate([("center", "vs. wrist center"), ("mean_hand", "vs. hand centroid")]):
        x = 300+284*i
        text(x+82, 298, label, 14, 'text-anchor="middle"')
        for j, c in enumerate(grid["main"]["cells"]):
            y = 325+32*j
            body, screen = divmod(j, 2)
            if i == 0:
                text(25, y, f'Body {"LR"[body]}   /   screen {"LR"[screen]}     (n = {c["n"]})')
            v = c["versus"][key]["net"]
            width = abs(v)*3.4
            start = x if v >= 0 else x-width
            color = "#006c68" if v > 0 else "#a14d30"
            s.append(f'<rect x="{start}" y="{y-12}" width="{width}" height="14" fill="{color}"/>')
            text(x+171, y, f"{v:+}", 14, f'fill="{color}" font-weight="bold"')
        s.append(f'<path d="M{x} 305v123" stroke="#546d80"/>')
    text(25, 462, "A uses 95% paired intervals. The dashed line marks the gain threshold. Inputs include annotated boxes and poses.", 13)
    return "\n".join(s+["</g></svg>", ""])


if __name__ == "__main__":
    first, second, dest = map(Path, sys.argv[1:])
    with dest.open("x") as f:
        f.write(chart(json.loads(first.read_bytes()), json.loads(second.read_bytes())))
