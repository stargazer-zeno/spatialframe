"""Draw MQ27 subgroup net corrections using only the public mirror.json file.

Usage: python -B scripts/mq27_chart.py mirror.json NEW.svg.
"""
import argparse
import json
from pathlib import Path


def draw(source, out):
    result = json.loads(source.read_bytes())
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 840 412" role="img">',
           '<title>MirrorQA. Net changes from using the marked-hand method, by hand order.</title>',
           '<rect width="840" height="412" fill="#f5f8fb"/>',
           '<g font-family="system-ui,sans-serif" fill="#17283c">']

    def label(x, y, text, size=16, weight=400, anchor="start"):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" '
                   f'text-anchor="{anchor}">{text}</text>')

    label(24, 39, "Where does hand marking change the answer?", 23, 700)
    label(24, 72, "MirrorQA training  /  240 questions  /  2 visual inputs per decision")
    label(24, 115, "Model and order", 15, 600)
    label(300, 115, "Net change within group (pp)", 15, 600)
    label(728, 115, "Fixed / lost", 15, 600, "middle")
    for tick in (-10, 0, 10, 20, 30, 40, 50):
        x = 300+6*tick
        c = "#263a52" if not tick else "#cbd5df"
        svg.append(f'<path d="M{x},135v181" stroke="{c}" stroke-dasharray="4 3"/>')
        label(x, 337, str(tick), 13, 400, "middle")
    for row, (model, group) in enumerate([("q4", "rare"), ("q8", "rare"), ("q4", "usual"), ("q8", "usual")]):
        d = result["models"][model]["common"]["strata"][group]
        v = 100*(d["gains"]-d["losses"])/d["n"]
        y = 156+46*row
        end = 300+6*v
        color = "#17657e" if model == "q4" else "#ba582b"
        label(24, y+6, f'{model[-1]}B   {group}  (n={d["n"]})')
        svg.append(f'<path d="M300,{y}H{end:.2f}" stroke="{color}" stroke-width="10"/>')
        svg.append(f'<circle cx="{end:.2f}" cy="{y}" r="6" fill="{color}"/>')
        label(round(end)+12 if v >= 0 else 315, y+6, f"{v:+.1f}" if v else "0.0", 16, 600)
        label(728, y+6, f'{d["gains"]} / {d["losses"]}', 16, 500, "middle")
    n = result["models"]["q4"]["common"]["strata"]["missing"]["n"]
    label(24, 386, f'{n} further questions use the original answer. Order is an RTMW estimate. No held-out evaluation.', 14)
    svg.append("</g></svg>")
    with out.open("x") as f:
        f.write("\n".join(svg)+"\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "out"):
        cli.add_argument(name, type=Path)
    draw(**vars(cli.parse_args()))
