"""Render MQ86 slot outcomes from the public aggregate only.

python3 -BI scripts/mq86_chart.py RESULTS_JSON NEW_SVG
"""
import html
import json
from pathlib import Path
import sys


def run(stats, out):
    panels = json.loads(stats.read_text())["panels"]
    navy, gray = "#132f42", "#486174"
    palette = ("#086c64", "#df9e3f", "#b35539", "#87939e")
    keys = ("both", "slot", "wrong", "tie")
    pieces = ['<svg xmlns="http://www.w3.org/2000/svg" width="1020" height="640" viewBox="0 0 1020 640" '
              'role="img" aria-labelledby="title desc">',
              '<title id="title">Do both display orders pick the correct hand?</title>',
              '<desc id="desc">The two order predictions are independent of the final fusion. '
              'Rates and counts compare full-person tiles and wrist crops for two frozen models.</desc>']

    def rect(x, y, width, height, color):
        pieces.append(f'<rect x="{x:.3f}" y="{y}" width="{width:.3f}" height="{height}" fill="{color}"/>')

    def text(x, y, words, size=15, color=navy, bold=False, anchor="start"):
        weight = 700 if bold else 400
        pieces.append(f'<text x="{x}" y="{y}" font-family="DejaVu Sans, sans-serif" '
                      f'font-size="{size}" text-anchor="{anchor}" fill="{color}" '
                      f'font-weight="{weight}">{html.escape(str(words))}</text>')

    rect(0, 0, 1020, 640, "#fafbf8")
    text(30, 32, "SPATIALFRAME   /   MQ86   •   TRAINING DATA", 14, palette[0], True)
    text(30, 74, "Can the model follow the hand when the tiles swap?", 30, bold=True)
    text(30, 104, "For each order, score the two ring colors together. Compare the two choices before fusion.", 16, gray)
    for j, name in enumerate(("Both correct", "Follows slot", "Both wrong", "Tied")):
        x = 30+j*164
        rect(x, 132, 14, 14, palette[j])
        text(x+21, 145, name, 15, bold=True)
    text(980, 145, "Counts in legend order", 14, gray, True, "end")
    for i, (panel, side, name) in enumerate((("transfer", "matched", "HICO"),
                                            ("mirror", "pairs", "MirrorQA"))):
        for j, model in enumerate(("q4", "q8")):
            y = 183+(2*i+j)*94
            d = panels[panel][model]["orders"][side]
            text(30, y+19, name+" "+model[1]+"B", 16, bold=True)
            text(30, y+45, "n = "+str(d["n"]), 15, gray)
            for m, code in enumerate(("G", "C")):
                top = y+m*30
                text(190, top+16, ["Body", "Crop"][m], 15, bold=True)
                start = 259.
                for b, k in enumerate(keys):
                    count = d[code][k]
                    length = 480*count/d["n"]
                    rect(start, top, length, 21, palette[b])
                    start += length
                    text(815+54*b, top+16, count, 16, bold=True, anchor="end")
                assert abs(start-739) < 1e-6
    rect(30, 553, 960, 1, "#c6d4d0")
    text(30, 583, "HICO uses matched action proxies. MirrorQA uses the final body-side answers.", 16, gray)
    text(30, 610, "Following a fixed display slot changes the selected physical hand. Shared errors are shown in red.", 15, navy)
    pieces.append("</svg>")
    with out.open("x") as f:
        f.write("\n".join(pieces)+"\n")


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
