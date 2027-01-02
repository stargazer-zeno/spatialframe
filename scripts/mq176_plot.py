"""Draw MQ176 grouped intervals and label-free conflicts from aggregates.

python3 -BI scripts/mq176_plot.py RESULTS COVERAGE NEW_SVG
The paired intervals use the full denominator and the concurrent colour run.
"""
import argparse
import json
from pathlib import Path
from xml.etree import ElementTree as ET


def draw(report, support):
    root = ET.Element("svg", xmlns="http://www.w3.org/2000/svg", width="1100", height="708",
                      viewBox="0 0 1100 708", role="img")
    ET.SubElement(root, "title").text = "Two ways to ask which limb is acting"
    ET.SubElement(root, "desc").text = (
        "Percentage point changes relative to choosing a colour, with grouped bootstrap "
        "intervals. The lower panel counts opposite decisions when the prompt or palette changes.")
    ink, muted, teal, amber = "#18374b", "#465f72", "#006d69", "#b14316"

    def label(x, y, s, size=15, bold=False, color=ink, anchor="start"):
        node = ET.SubElement(root, "text", x=str(x), y=str(y), fill=color,
                             style=f"font:{'bold' if bold else 'normal'} {size}px DejaVu Sans,sans-serif")
        node.set("text-anchor", anchor)
        node.text = str(s)

    def rect(x, y, w, h, color):
        ET.SubElement(root, "rect", x=str(x), y=str(y), width=str(w), height=str(h), fill=color)

    def line(x1, y1, x2, y2, fill, width):
        ET.SubElement(root, "line", x1=str(x1), y1=str(y1), x2=str(x2), y2=str(y2),
                      stroke=fill, **{"stroke-width":str(width), "stroke-linecap":"round"})

    rect(0, 0, 1100, 708, "#f8fafc")
    label(36, 42, "Does verifying one candidate improve the answer?", 26, True)
    label(36, 71, "MirrorQA training archive    /    609 questions    /    223 interventions    /    386 unchanged", 16, color=muted)
    rows = report["scopes"]["all"]["models"]
    methods = (("R", "Verify red"), ("B", "Verify blue"), ("J", "Combine both"),
               ("U", "Fixed palette 0"), ("V", "Fixed palette 1"))
    lo = [abs(v) for r in rows.values() for k, _ in methods for v in r[k]["vs_L"]["interval_pp"]]
    lo += [abs(z[k]["vs_L"]["delta_pp"]) for z in rows.values() for k, _ in methods]
    bound = max(2, 2*int(max(lo)/2+1))
    label(36, 111, "A   Difference from colour choice in percentage points", 18, True)
    label(251, 145, "Backbone", 14, True, muted)
    label(860, 145, "Change", 14, True, muted)
    label(965, 145, "Fix / harm", 14, True, muted)
    rect(22, 156, 1056, 59, "#e2f2ef")
    for mark in (-bound, -bound/2, 0, bound/2, bound):
        pos = 598+227*mark/bound
        line(pos, 156, pos, 461, "#627d90" if not mark else "#d6e1e8", 1.5)
        label(pos, 145, f"{mark:g}", 14, False, muted, "middle")
    for j, (k, name) in enumerate(methods):
        y = 176+j*62
        label(36, y+15, k+"   "+name, 16, k == "R")
        for i, (tag, model, color) in enumerate((("q4", "4B", teal), ("q8", "8B", amber))):
            z = rows[tag][k]["vs_L"]
            mid = y+24*i
            x1, x2 = [598+227*v/bound for v in z["interval_pp"]]
            x = 598+227*z["delta_pp"]/bound
            line(x1, mid, x2, mid, color, 3)
            for cap in (x1, x2):
                line(cap, mid-4, cap, mid+4, color, 2)
            ET.SubElement(root, "circle", cx=str(x), cy=str(mid), r="5.5", fill=color)
            label(252, mid+5, model, 15, True, color)
            label(860, mid+5, f"{z['delta_pp']:+.2f}", 15, True, color)
            label(965, mid+5, f"{z['fixed']} / {z['harmed']}")
    label(36, 489, "The primary comparison is shaded. Bars are 95% grouped intervals. J uses twice as many model inputs.", 15, color=muted)
    line(36, 513, 1064, 513, "#d3dfe6", 1)
    label(36, 546, "B   Opposite choices on the 223 paired questions", 18, True)
    for j, (k, name) in enumerate((("L", "Colour choice across swaps"), ("RB", "Verify red vs blue"),
                                   ("UV", "Fixed palette 0 vs 1"))):
        x = 36+348*j
        label(x, 579, name, 15, True)
        for i, (tag, model, color) in enumerate((("q4", "4B", teal), ("q8", "8B", amber))):
            v = support["models"][tag][k]["oppose"]
            y = 599+28*i
            label(x, y+10, model, 14, True, color)
            rect(x+42, y, 211, 10, "#dce5ec")
            rect(x+42, y, 211*v/223, 10, color)
            label(x+268, y+10, v, 14, True)
    label(36, 682, "Opposition requires two explicit choices. Unresolved answers remain in the accuracy denominator.", 14, color=muted)
    return ET.tostring(root, encoding="unicode")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("report", type=Path)
    cli.add_argument("support", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    svg = draw(json.loads(args.report.read_bytes()), json.loads(args.support.read_bytes()))
    ET.fromstring(svg)
    with args.out.open("x") as f:
        print(svg, file=f)
