"""Render the paired MQ77 ceilings and full population comparison as an SVG.

python3 -BI scripts/mq77_chart.py SUMMARY RECOUNT NEW_SVG
Only aggregate results are needed.
"""
import json
from pathlib import Path
import sys


def chart(summary, audit):
    p = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 968 585" role="img">',
         '<title>How much of the hindsight advantage survived?</title>',
         '<desc>In two HICO training models the four-cell bound is much smaller than the '
         'photo oracle. A learned third query has no reliable benefit.</desc>',
         '<rect width="968" height="585" fill="#f7fafc"/>',
         '<g font-family="DejaVu Sans, sans-serif" fill="#122f44">']

    def label(x, y, msg, size=15, weight=400, anchor="start"):
        p.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" '
                 f'text-anchor="{anchor}">{msg}</text>')

    def rect(x, y, width, height, color):
        p.append(f'<rect x="{x}" y="{y}" width="{width}" height="{height}" fill="{color}" rx="2"/>')

    label(32, 42, "Most of the apparent repair opportunity vanishes", 24, 700)
    label(32, 73, "Net correct vs. always completing the action pair on 114 photos with aligned automatic wrists.")
    rows = (("Photo oracle", "extra_photo", "#8198af"), ("Four-cell oracle", "extra_cell", "#147976"),
            ("Source policy", "net", "#b74925"))
    for i, (title, key, color) in enumerate(rows):
        rect(32 + 241*i, 100, 20, 12, color)
        label(62 + 241*i, 112, title)
    for tick in (-2, 0, 4, 8, 12):
        x = 246 + tick * 45
        rect(x, 140, 1, 184, "#364f65" if tick == 0 else "#d7e3eb")
        label(x, 348, str(tick), 14, anchor="middle")
    for i, key in enumerate(("q4", "q8")):
        d = summary["automatic"][key]["transfer"]["runs"]["hash"]
        y = 155 + 101*i
        label(32, y+29, ["4B", "8B"][i], 19, 700)
        for j, (_, metric, color) in enumerate(rows):
            value = (d["ceilings"] if j < 2 else d["contrasts"]["own_minus_A"])[metric]
            x = 246 + 45*value
            rect(min(246, x), y + j*23, max(abs(value)*45, 2), 15, color)
            label(x + (10 if value >= 0 else -10), y + j*23+13, f"{value:+d}" if value else "0",
                  15, 600, "start" if value >= 0 else "end")
    rect(32, 372, 900, 1, "#bfced8")
    label(32, 408, "All 242 photos with the same fallback for missing pairs", 19, 700)
    for x, title in zip((32, 405, 587, 777), ("Policy", "Visual inputs", "Correct, 4B", "Correct, 8B")):
        label(x, 441, title, 14, 700)
    for i, (k, name) in enumerate((("A", "Fixed wrist rule"), ("A_route", "Rule + learned choice"))):
        a, b = [audit["full"][key]["methods"][k] for key in ("q4", "q8")]
        for x, value in zip((32, 405, 587, 777), (name, a["logical"], a["correct"], b["correct"])):
            label(x, 473+32*i, value, 17)
    label(32, 552, "The oracles use outcomes. The source policy sees only two initial scores. Person boxes are given.", 14)
    return "\n".join(p + ["</g></svg>"]) + "\n"


if __name__ == "__main__":
    a, b, out = map(Path, sys.argv[1:])
    with out.open("x") as fp:
        fp.write(chart(json.loads(a.read_bytes()), json.loads(b.read_bytes())))
