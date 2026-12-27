"""Build the MQ79 vector figure from the three frozen aggregate JSON tables.

python3 -BI scripts/mq79_chart.py AUDIT SCORES SCOPE NEW_SVG
The main and post-hoc panels use distinct support criteria.
"""
import argparse
import html
import json
from pathlib import Path


def run(audit, scores, scope, out):
    a, b, c = [json.loads(x.read_bytes()) for x in (audit, scores, scope)]
    n = a["rows"]["all"]["counts"]
    body = ['<svg xmlns="http://www.w3.org/2000/svg" width="980" height="674" viewBox="0 0 980 674">',
            '<title>What can switching visual axes change?</title>',
            '<desc>Four reversals among 25 eligible cases. The bottom panel expands coverage after the primary analysis.</desc>',
            '<rect width="980" height="674" fill="#ffffff"/>',
            '<g font-family="DejaVu Sans,sans-serif" fill="#132839">']
    dark, green, orange = "#132839", "#007366", "#b04714"

    def label(x, y, text, size=14, weight=400, fill=dark, align="start"):
        body.append(f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{align}" '
                    f'fill="{fill}" font-weight="{weight}">{html.escape(text)}</text>')

    def bar(x, y, w, h, color):
        body.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="3" fill="{color}"/>')

    label(34, 41, "What can switching visual axes change?", 25, 700)
    label(34, 71, "MirrorQA training questions   /   Fixed candidates   /   Shared 4B visual tools", 15)
    bar(32, 99, 916, 206, "#f1f6f9")
    label(48, 128, "Primary analysis", 16, 700)
    for i, (title, key) in enumerate([("Lower-limb pairs", "all"), ("Resolved question", "requested"),
                                     ("Both directions stable", "live"), ("Disagree", "reverse")]):
        v = n[key]["n"]
        label(48, 166+37*i, title)
        width = v*2.65
        bar(222, 152+37*i, width, 16, green if i < 3 else orange)
        label(229+width, 166+37*i, str(v), 14, 700)
    label(552, 128, "Correct on the same 25 questions", 16, 700)
    for i, (name, key) in enumerate([("Baseline M", "M"), ("Question choice", "semantic"),
                                     ("Swapped choice", "swapped"), ("Fixed torso", "H"),
                                     ("Fixed travel", "T")]):
        v = b["models"]["q4"]["scores"]["available"]["hits"][key]
        label(552, 161+30*i, name)
        bar(699, 149+30*i, v*10, 14, green if key == "semantic" else "#7693a5")
        label(918, 161+30*i, str(v), 14, 700, dark, "end")
    label(34, 348, "Follow-up with each tool acting independently", 18, 700)
    label(34, 375, "Net correct vs. M over all 609 questions. Each tool keeps M on unavailable rows.", 14)
    label(36, 412, "Proxy", 14, 700)
    label(270, 412, "Used / 67", 14, 700)
    label(390, 412, "4B baseline", 14, 700, green)
    label(685, 412, "8B baseline", 14, 700, orange)
    for i, (name, k) in enumerate([("Camera inverse depth", "C"), ("Nose vs. ears", "head"),
                                   ("Lower on screen", "low"), ("Fixed torso", "H"),
                                   ("Question choice", "semantic"), ("Fixed travel", "T")]):
        y = 442+35*i
        label(36, y, name)
        label(329, y, str(c["models"]["q4"][k]["all"]["used"]), 14, 400, dark, "end")
        for base, x, color in [("q4", 432, green), ("q8", 727, orange)]:
            value = c["models"][base][k]["all"]["net"]
            bar(x+10*min(0,value), y-12, abs(value)*10, 13, color)
            label(x+230, y, f"{value:+d}", 14, 700, color, "end")
    label(34, 654, "The follow-up was motivated by the first results. Both panels reuse exposed training data.", 13)
    with out.open("x") as fp:
        print("\n".join(body+["</g></svg>"]), file=fp)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("audit", "scores", "scope", "out"):
        cli.add_argument(k, type=Path)
    run(**vars(cli.parse_args()))
