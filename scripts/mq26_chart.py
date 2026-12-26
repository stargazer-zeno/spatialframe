"""Render the MQ26 coverage and one-answer comparisons from public JSON files.

Usage: python -B scripts/mq26_chart.py score.json single.json NEW.svg.
Only the standard library is needed. No input images or model files.
"""
import argparse
import json
from pathlib import Path


def draw(score, single, out):
    g = json.loads(score.read_bytes())["coverage"]
    m = json.loads(single.read_bytes())["models"]
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 900 488" role="img">',
           '<title>MirrorQA training questions. Joint coverage and post-hoc paired effects.</title>',
           '<rect width="900" height="488" fill="#f6f8fa"/>',
           '<g font-family="system-ui,sans-serif" fill="#182635">']

    def label(x, y, text, size=15, weight=400, anchor="start", color="#182635"):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" '
                   f'text-anchor="{anchor}" fill="{color}">{text}</text>')

    label(28, 40, "MirrorQA  /  Training only", 23, 700)
    label(28, 72, "Which hand?    324 questions   ·   184 with two tool candidates", 16)
    label(28, 119, "Shoulder × hand order", 18, 700)
    label(28, 146, "RTMW signs in the strict subset", 14)
    for col, h in enumerate("-+"):
        label(166+108*col, 180, "Hand "+h, anchor="middle")
    for row, s in enumerate("-+"):
        label(29, 230+79*row, "Shoulder "+s, 13)
        for col, h in enumerate("-+"):
            c = "#174f67" if h == s else "#a2432c"
            x, y = 115+108*col, 193+79*row
            svg.append(f'<rect x="{x}" y="{y}" rx="6" width="101" height="72" fill="{c}"/>')
            label(x+50, y+46, g["strict"][s+h]["n"], 26, 700, "middle", "white")
    label(29, 381, f'{g["strict"]["conflict"]["n"]} disagreements in {g["common"]["n"]} questions', 15, 600)
    label(29, 407, f'{g["removed"]["rare"]} of {g["all"]["rare"]} rare orders excluded by screening', 13)
    label(379, 119, "Single answer vs. original two-view mean", 18, 700)
    label(379, 146, "Post-hoc change in percentage points   ·   95% cluster interval", 14)
    for tick in (-4, -2, 0, 2, 4, 6):
        x = 665+25*tick
        color = "#344f5e" if tick == 0 else "#d4dee4"
        svg.append(f'<path d="M{x},175v199" stroke="{color}" stroke-dasharray="4 3"/>')
        label(x, 395, tick, 13, anchor="middle")
    for row, (k, arm) in enumerate([("q4", "B_A"), ("q8", "B_A"), ("q4", "R_A"), ("q8", "R_A")]):
        r = m[k]["all"]["contrasts"][arm]
        a, b = [665+25*v for v in r["ci_pp"]]
        mid = 665+25*r["delta_pp"]
        y = 200+47*row
        c = "#174f67" if arm == "B_A" else "#a2432c"
        label(379, y+5, k[1]+"B   "+("All available" if arm == "B_A" else "Rare only"), 15)
        svg.append(f'<path d="M{a:.2f},{y} H{b:.2f}" stroke="{c}" stroke-width="3"/>')
        svg.append(f'<circle cx="{mid:.2f}" cy="{y}" r="6" fill="{c}"/>')
        label(868, y+5, f'{r["delta_pp"]:+.2f}', 15, 600, "end", c)
    label(28, 456, "Tool signals are unverified. Two VLM inputs per question, with different pixel budgets and pose costs.", 15)
    svg.append("</g></svg>")
    with out.open("x") as f:
        f.write("\n".join(svg)+"\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("score", "single", "out"):
        cli.add_argument(name, type=Path)
    draw(**vars(cli.parse_args()))
