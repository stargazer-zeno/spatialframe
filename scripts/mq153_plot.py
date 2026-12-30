"""Render MQ153 aggregated counts and participant bootstrap intervals as SVG.

python -B scripts/mq153_plot.py REGION_JSON NEW_SVG
The two panels separate absolute criterion dependence from the paired contrast.
"""
import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET


def plot(results):
    ink, subtle, blue, green = "#162741", "#475b71", "#426491", "#00746b"
    svg = ET.Element("svg", xmlns="http://www.w3.org/2000/svg", viewBox="0 0 1120 404",
                     width="1120", height="404", role="img")
    ET.SubElement(svg, "title").text = "VISOR training splits, same decisions under two return-box definitions"
    ET.SubElement(svg, "desc").text = ("The absolute hit count falls when using local hand boxes. "
                                      "The difference in the two paired gains has an interval spanning zero.")
    ET.SubElement(svg, "rect", width="1120", height="404", fill="#ffffff")

    def label(x, y, text, size=15, color=ink, bold=False, align="start"):
        a = {"x": str(x), "y": str(y), "fill": color, "font-size": str(size), "text-anchor": align,
             "font-family": "DejaVu Sans, sans-serif", "font-weight": "bold" if bold else "normal"}
        ET.SubElement(svg, "text", a).text = str(text)

    def line(x, y, xx, yy, width=1, color="#dbe4e9"):
        a = dict(x1=str(x), x2=str(xx), y1=str(y), y2=str(yy), stroke=color)
        a["stroke-width"] = str(width)
        ET.SubElement(svg, "line", a)

    def axis(delta):
        return 842+delta*29

    label(28, 37, "Same hand and object choices, different return regions", 24, bold=True)
    label(28, 65, "VISOR training data    /    794 questions    /    23 participants    /    320 segmentation requests",
          15, subtle)
    line(28, 84, 1090, 84)
    label(28, 116, "Joint hits", 18, bold=True)
    label(585, 116, "J minus PT  (percentage points)", 18, bold=True)
    line(554, 100, 554, 319)
    for n in (0, 100, 200, 300):
        x = 165+n
        line(x, 135, x, 296)
        label(x, 317, n, 14, subtle, align="middle")
    for t in (-4, -2, 0, 2, 4, 6):
        x = axis(t)
        line(x, 135, x, 296, 1.6 if t == 0 else 1, "#8496a3" if t == 0 else "#dbe4e9")
        label(x, 317, t, 14, subtle, align="middle")
    for key, desc, y in (("combined", "Hand + arm", 167), ("local", "Hand only", 252)):
        if results[key]["full"]["n"] != 794:
            raise ValueError("denominator")
        label(28, y+6, desc, 15, bold=True)
        for name, tag, offset, color in (("A", "PT", -14, blue), ("J", "J", 14, green)):
            value = results[key]["full"]["counts"][name]["hits"][2]
            label(151, y+offset+5, tag, 14, color, True, "end")
            line(165, y+offset, 165+value, y+offset, 16, color)
            label(175+value, y+offset+5, value, 15, color, True)
    for key, desc, y in (("combined", "Hand + arm", 153), ("local", "Hand only", 213),
                         ("local_minus_combined", "Change", 273)):
        v = results["contrasts"]["J"][key]["single"]
        hue = green if key != "local_minus_combined" else blue
        a, b = v["ci"]
        label(585, y+5, desc, 15, ink, True)
        line(axis(a), y, axis(b), y, 3, hue)
        for x in (axis(a), axis(b)):
            line(x, y-6, x, y+6, 2, hue)
        ET.SubElement(svg, "circle", cx=str(axis(v["pp"])), cy=str(y), r="6", fill=hue)
        label(1090, y+5, f"{v['pp']:+.2f}", 15, hue, True, "end")
    line(28, 338, 1090, 338)
    label(28, 362, "PT is the fixed policy. J ranks hand-object pairs. Only the returned hand region changes.", 15, subtle)
    label(28, 386, "Intervals use 10,000 paired participant draws. Change = hand-only gain minus hand-and-arm gain.", 15, subtle)
    ET.indent(svg)
    return ET.tostring(svg, encoding="unicode")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    result = plot(json.loads(a.source.read_bytes()))
    with a.out.open("x") as f:
        print(result, file=f)
