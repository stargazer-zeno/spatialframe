"""Render the two-model paired differences from MQ23 aggregate scores.

Run with python -B scripts/mq23_chart.py SCORE.json NEW.svg. No row data.
"""
import json
from pathlib import Path
import sys


def draw(data):
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 850 332" role="img" aria-labelledby="t d">',
           '<title id="t">MirrorQA training questions, arm readout compared with three controls</title>',
           '<desc id="d">The balanced torso readout falls behind the pose tool for both backbones.</desc>',
           '<rect width="850" height="332" fill="#f8fafc"/>',
           '<g font-family="system-ui, sans-serif" fill="#19324d">']

    def label(x, y, text, size=14, attrs=""):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" {attrs}>{text}</text>')

    def x(pp):
        return 500+19*pp

    label(26, 33, "MirrorQA  ·  Does torso alignment improve hand answers?", 21, 'font-weight="bold"')
    label(26, 57, "Balanced torso readout minus control, percentage points  /  264 training questions")
    for pp in range(-15, 11, 5):
        color = "#536780" if pp == 0 else "#dae3ec"
        svg.append(f'<path d="M{x(pp)} 76v196" stroke="{color}"/>')
        label(x(pp), 288, pp, 12, 'text-anchor="middle"')
    for i, (key, name) in enumerate([("hard_tool", "RTMW identity"), ("reverse_screen", "Reverse screen"),
                                     ("xy_bal", "Balanced image axes")]):
        y = 96+i*68
        label(26, y+16, name)
        for j, (branch, color) in enumerate([("q4", "#00796b"), ("q8", "#6341a0")]):
            value = data[branch]["versus"][key]
            a, b = value["ci"]
            yy = y+j*23
            svg.append(f'<path d="M{x(a):.1f} {yy}H{x(b):.1f}" stroke="{color}" stroke-width="3"/>')
            svg.append(f'<circle cx="{x(value["pp"]):.1f}" cy="{yy}" r="5" fill="{color}"/>')
            label(720, yy+5, f'{branch[1]}B   {value["pp"]:+.2f}', 14, f'fill="{color}" font-weight="bold"')
    label(26, 316, "Intervals are paired 95% bootstrap estimates. Each comparison keeps the same action predictions.", 13)
    return "\n".join(svg+["</g></svg>", ""])


if __name__ == "__main__":
    source, dest = map(Path, sys.argv[1:])
    with dest.open("x") as out:
        out.write(draw(json.loads(source.read_bytes())))
