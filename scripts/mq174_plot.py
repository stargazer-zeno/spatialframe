"""Draw the frozen MQ174 counts with the standard library.

Run python3 -BI scripts/mq174_plot.py RESULTS_JSON NEW_SVG.
"""
import argparse
import json
from pathlib import Path
from xml.etree import ElementTree as ET


def plot(data):
    section = data["sections"]
    svg = ET.Element("svg", xmlns="http://www.w3.org/2000/svg",
                     width="960", height="486", viewBox="0 0 960 486",
                     role="img")
    ET.SubElement(svg, "title").text = "MirrorQA training subset | Which foot is ahead?"
    ET.SubElement(svg, "desc").text = (
        "Each row shows direct successes, successes retained from the height "
        "rule, and errors. The three answer models share one decision per question.")

    def box(x, y, w, h, color):
        ET.SubElement(svg, "rect", x=str(x), y=str(y), width=str(w),
                      height=str(h), fill=color, rx="2")

    def label(x, y, value, size=15, weight="normal", color="#102e44"):
        tag = ET.SubElement(svg, "text", x=str(x), y=str(y), fill=color,
                            style=f"font:{weight} {size}px DejaVu Sans,sans-serif")
        tag.text = str(value)

    box(0, 0, 960, 486, "#f8fafc")
    label(30, 40, "Which foot is ahead?", 26, "bold")
    main = section["main"]
    n = main["n"]
    label(30, 68, f"MirrorQA training archive  /  {n} selected questions  /  "
          f"{main['groups']} linked groups  /  one shared decision per question")
    colors = ["#00796b", "#84bfe2", "#d55937"]
    for x, name, color in zip([30, 246, 534], ["Correct directly", "Correct via height fallback", "Wrong"], colors):
        box(x, 93, 15, 15, color)
        label(x + 24, 106, name)
    for x, name in zip((30, 268, 645, 753, 852),
                       ("Rule", "Each square is one question", "Total", "Step", "Board")):
        label(x, 148, name, 14, "bold", "#45596c")
    rules = ["H   Height", "C   Camera depth", "I    Facing sign", "B   Body axis",
             "R   Step B, board C", "S   Step C, board B"]
    for i, name in enumerate(rules):
        key = name[0]
        y = 181 + 41 * i
        label(30, y, name, weight="bold" if key in "BR" else "normal")
        row = main["methods"][key]
        a = row["correct_tool"]
        b = row["correct_fallback"]
        assert a + b == row["correct"] <= n
        for j in range(n):
            box(268 + 19 * j, y - 14, 16, 16, colors[0 if j < a else 1 if j < a+b else 2])
        for x, group in zip((645, 753, 852), ("main", "step", "board")):
            part = section[group]
            label(x, y, f"{part['methods'][key]['correct']}/{part['n']}", 16, "bold")
    box(30, 412, 900, 1, "#cbd5e1")
    label(30, 440, "The five depth rules share the same two views per image. Height uses no depth.", 14)
    label(30, 463, "Counts include fallbacks. The subset was previously analyzed and cannot establish generalization.", 14)
    return ET.tostring(svg, encoding="unicode")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    content = plot(json.loads(args.results.read_text(encoding="utf-8")))
    ET.fromstring(content)
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(content + "\n")
