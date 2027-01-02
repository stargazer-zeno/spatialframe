"""Plot MQ175 per-round majority outcomes and dissent counts from aggregates.

python3 -BI scripts/mq175_plot.py RESULTS_JSON DISSENT_JSON NEW_SVG
Only standard library modules are used. Counts are never pooled as new items.
"""
import argparse
import json
from pathlib import Path
from xml.etree import ElementTree as ET


def draw(results, cells):
    root = ET.Element("svg", xmlns="http://www.w3.org/2000/svg", width="1000",
                      height="640", viewBox="0 0 1000 640", role="img")
    ET.SubElement(root, "title").text = "Shared pose answers and independent reviews"
    ET.SubElement(root, "desc").text = (
        "Staggering the same visual reviews improves on synchronous review. "
        "The original tool path has the most correct majority decisions.")
    ink, accent, warm, muted = "#153549", "#08786d", "#c34b27", "#506578"

    def text(x, y, s, size=15, bold=False, fill=ink, align="start"):
        node = ET.SubElement(root, "text", x=str(x), y=str(y), fill=fill,
                             style=f"font:{'bold' if bold else 'normal'} {size}px DejaVu Sans,sans-serif")
        node.set("text-anchor", align)
        node.text = str(s)

    def box(x, y, width, height, fill):
        ET.SubElement(root, "rect", x=str(x), y=str(y), width=str(width),
                      height=str(height), rx="2", fill=fill)

    box(0, 0, 1000, 640, "#f7fafb")
    text(38, 43, "When do extra reviews help?", 27, True)
    text(38, 73, "MirrorQA training archive   /   609 questions   /   322 shared tool decisions   /   three answer models", fill=muted)
    text(38, 119, "A   Outcomes per allocation round", 18, True)
    text(276, 152, "Majority correct  /  609", 14, True, muted)
    text(670, 152, "No model correct  /  609", 14, True, muted)
    rows = [("Original Full", "Full"), ("Synchronous", "X_sync2"),
            ("Staggered", "X_stagger2"), ("All three review", "X_all")]
    for j, (title, key) in enumerate(rows):
        r = results["totals"][key]
        y = 178+37*j
        text(38, y+3, title, 16, j in (0, 2))
        for x, col, length, top, color in ((276, "majority", 295, 609, accent),
                                           (670, "missed", 208, 80, warm)):
            v = r[col]/r["rounds"]
            box(x, y-11, length, 15, "#dce5eb")
            box(x, y-11, length*v/top, 15, color)
            text(x+length+12, y+2, f"{v:.2f}", 15, True)
    text(38, 329, "Only the middle two rows match each model’s cumulative inputs. Fewer simultaneous misses is better.", 14, fill=muted)
    box(38, 350, 916, 1, "#c7d6df")
    text(38, 388, "B   When reviewers disagree with the tool", 18, True)
    for x, t, color in ((600, "Tool right", accent), (777, "Tool wrong", warm)):
        box(x, 375, 14, 14, color)
        text(x+23, 388, t, 15, True)
    data = cells["cells"]["eligible"]["X"]
    for i in range(4):
        d = next(v for v in data if v["dissent"] == i and not v["empty"])
        good, bad = d["tool_right"], d["tool_wrong"]
        total = good + bad
        y = 428+37*i
        text(38, y, f"{i} of 3 oppose tool")
        box(276, y-14, 3.65*good, 17, accent)
        box(276+3.65*good, y-14, 3.65*bad, 17, warm)
        text(785, y, f"{good} right, {bad} wrong", 15, True)
    ties = sum(r["tool_right"]+r["tool_wrong"] for r in data if r["empty"])
    text(38, 583, f"Panel B shows {322-ties} complete review triples. The {ties} triples with abstentions remain in panel A.", 14, fill=muted)
    text(38, 610, "X uses the archived marking prompt when both candidates exist. Otherwise the reviewer sees the original image.", 14, fill=muted)
    return ET.tostring(root, encoding="unicode")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("results", type=Path)
    cli.add_argument("dissent", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    svg = draw(json.loads(args.results.read_bytes()), json.loads(args.dissent.read_bytes()))
    ET.fromstring(svg)
    with args.out.open("x") as stream:
        print(svg, file=stream)
