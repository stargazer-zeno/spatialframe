"""Draw a standalone vector figure from MQ75 summary and referral aggregates.

python3 -BI scripts/mq75_chart.py SUMMARY AUDIT NEW.svg
"""
import json
from pathlib import Path
import sys


def chart(metrics, audit):
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 940 555" role="img">',
             '<title>Matched training and the shape sensitivity of contact routing</title>',
             '<desc>Intervals for X versus four strong controls include zero. '
             'Boxes induce more accepted errors than polygons.</desc>',
             '<rect width="940" height="555" fill="#f8fafc"/>',
             '<g font-family="DejaVu Sans, sans-serif" fill="#162e42">']

    def label(x, y, text, size=15, weight=400, anchor="start"):
        parts.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" '
                     f'text-anchor="{anchor}">{text}</text>')

    def line(x1, y1, x2, y2, color, width=1):
        parts.append(f'<path d="M{x1:.1f} {y1} L{x2:.1f} {y2}" stroke="{color}" '
                     f'stroke-width="{width}"/>')

    def scale(pp):
        return 434 + 247 * pp

    label(32, 40, "Does matching the two questions improve contact selection?", 23, 700)
    label(32, 69, "X minus control, percentage points on both-correct frames. Positive favors X.", 16)
    for tick in [-.8, -.4, 0, .4, .8]:
        line(scale(tick), 90, scale(tick), 246, "#62758a" if tick == 0 else "#d5dfe7")
        label(scale(tick), 268, f"{tick:g}", 13, anchor="middle")
    for i, (arm, name) in enumerate([("B", "Per-target"), ("P", "Pair margin"),
                                     ("S", "Shuffled"), ("G", "Fixed contact")]):
        row = metrics["X_minus"][arm]["both"]
        lo, hi = row["ci95"]
        val = row["pp"]
        y = 110 + 39 * i
        label(32, y + 5, f"{arm}    {name}", 16)
        line(scale(lo), y, scale(hi), y, "#116976", 3)
        parts.append(f'<circle cx="{scale(val):.1f}" cy="{y}" r="6" fill="#0b5968"/>')
        label(665, y + 5, f"{val:+.2f}  [{lo:+.2f}, {hi:+.2f}]", 15, 600)
    label(32, 298, "95% participant bootstrap intervals. Center and separate penalties are outside this zoom.", 14)
    line(32, 319, 908, 319, "#c0ccd6")
    label(32, 354, "How many errors pass through without review?", 22, 700)
    label(32, 381, "Follow-up on 19,016 training queries. Same tolerance rule, different privileged inputs.", 15)
    for i, (key, name) in enumerate([("polygon", "Masks"), ("rectangle", "Filled boxes")]):
        row = audit[key]
        accepted = row["accepted"]
        missed = accepted - row["accepted_correct"]
        rate = 100 * missed / accepted
        y = 421 + 45 * i
        label(32, y + 5, name, 16)
        line(186, y, 186 + 36 * rate, y, "#a94326", 20)
        label(650, y + 5, f"{rate:.2f}%  ({missed:,} / {accepted:,})", 15, 600)
    label(32, 519, "VISOR training annotations only. No automatic masks, anatomical predictions or benchmark results.", 14)
    return "\n".join(parts + ["</g></svg>"]) + "\n"


if __name__ == "__main__":
    a, b, out = map(Path, sys.argv[1:])
    with out.open("x") as fp:
        fp.write(chart(json.loads(a.read_bytes()), json.loads(b.read_bytes())))
