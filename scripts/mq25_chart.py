"""Plot the MQ25 supervised comparison and rare-case teacher agreement.

Usage: python -B scripts/mq25_chart.py SCORE.json NEW.svg.
Only aggregate data, no individual training examples.
"""
import json
from pathlib import Path
import sys


def draw(score):
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 880 416" role="img" aria-labelledby="t d">',
           '<title id="t">Can a single image readout recover two teacher signals?</title>',
           '<desc id="d">Both backbones lose correct answers versus direct supervision. Neither identifies any of the 26 rare hand order cases with the main identity readout.</desc>',
           '<rect width="880" height="416" fill="#f6f9fb"/>',
           '<g font-family="system-ui, sans-serif" fill="#183552">']

    def label(x, y, msg, size=14, extra=""):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" {extra}>{msg}</text>')

    label(28, 34, "MirrorQA   /   Separating the action hand from its anatomical side", 21, 'font-weight="bold"')
    label(28, 64, "A   Both option orders correct, compared with direct supervision   ·   324 training questions")
    def x(pp):
        return 560+43*pp
    for tick in (-8, -6, -4, -2, 0, 2):
        color = "#344f68" if tick == 0 else "#d5e1ea"
        svg.append(f'<path d="M{x(tick)} 76v82" stroke="{color}"/>')
        label(x(tick), 177, tick, 12, 'text-anchor="middle"')
    label(240, 198, "Change in percentage points with 95% paired intervals", 13)
    label(28, 234, "B   Both orders match the identity teacher   ·   26 rare cases and 158 common cases")
    for i, (key, color) in enumerate([("q4", "#166665"), ("q8", "#65459b")]):
        m = score["models"][key]
        delta = m["versus"]["direct"]
        a, b = delta["ci_pp"]
        y = 99+40*i
        label(28, y+5, f'{key[1]}B', 16, f'fill="{color}" font-weight="bold"')
        label(80, y+5, f'{m["arms"]["direct"]["both"]} → {m["arms"]["product"]["both"]}')
        svg.append(f'<path d="M{x(a):.2f} {y}H{x(b):.2f}" stroke="{color}" stroke-width="3"/>')
        svg.append(f'<circle cx="{x(delta["delta_pp"]):.2f}" cy="{y}" r="5" fill="{color}"/>')
        label(667, y+5, f'{delta["delta_pp"]:+.2f}  [{a:.2f}, {b:.2f}]', 13)
        for j, (arm, title) in enumerate([("uv", "Main"), ("centered", "Mean removed"), ("roll", "Half-turn")]):
            cx = 162+j*244
            if i == 0:
                label(cx+60, 263, title, 14, 'text-anchor="middle" font-weight="bold"')
            yy = 291+i*42
            if not j:
                label(28, yy+5, f'{key[1]}B', 16, f'fill="{color}" font-weight="bold"')
            common, rare = m["agreement"][arm]["identity"]["levels"]
            for k, d in enumerate([rare, common]):
                width = 124*d["both"]/d["n"]
                row = yy-8+15*k
                opacity = 1 if k == 0 else .35
                svg.append(f'<path d="M{cx} {row}h124" stroke="#e3eaf0" stroke-width="8"/>')
                svg.append(f'<path d="M{cx} {row}h{width:.2f}" stroke="{color}" opacity="{opacity}" stroke-width="8"/>')
                label(cx-8, row+4, ["rare", "usual"][k], 12, 'text-anchor="end"')
                label(cx+134, row+4, f'{d["both"]}/{d["n"]}', 12)
    label(28, 392, "Agreement uses a pose tool as reference. The auxiliary checks in panel B do not replace the answer metric.", 13)
    return "\n".join(svg+["</g></svg>", ""])


if __name__ == "__main__":
    source, dest = map(Path, sys.argv[1:])
    with dest.open("x") as out:
        out.write(draw(json.loads(source.read_bytes())))
