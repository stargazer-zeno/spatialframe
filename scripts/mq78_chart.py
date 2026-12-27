"""Generate a vector plot of MQ78 paired training differences.

python3 -BI scripts/mq78_chart.py SUMMARY OVERLAP NEW_SVG
Uses the aggregate reports only. Positions encode percentage points.
"""
import argparse
import html
import json
from pathlib import Path


def run(summary, overlap, out):
    data, audit = [json.loads(p.read_bytes()) for p in (summary, overlap)]
    colors = ("#05675f", "#ad4a12")
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="960" height="696" viewBox="0 0 960 696">',
           '<title>MQ78 paired changes on exposed training sets</title>',
           '<desc>Each interval resamples nouns or connected groups. Positive changes favor the replacement.</desc>',
           '<rect width="960" height="696" fill="#fff"/>',
           '<g font-family="DejaVu Sans, sans-serif" fill="#182938">']

    def text(x, y, s, size=14, weight=400, color="#182938", anchor="start"):
        svg.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" fill="{color}" '
                   f'font-size="{size}" font-weight="{weight}">{html.escape(s)}</text>')

    def axis(t):
        return 486+24*t

    text(26, 37, "Does a better wrist location fix the answer?", 24, 700)
    text(26, 65, "Change in correct answers (percentage points)   /   95% paired group bootstrap", 15)
    for i, label in enumerate(("4B", "8B")):
        text(800+i*64, 63, label, 16, 700, colors[i])
    for t in range(-8, 11, 2):
        color = "#718096" if not t else "#e0e8ee"
        svg.append(f'<path d="M{axis(t)},104 V632" stroke="{color}" stroke-width="1.4"/>')
        text(axis(t), 96, str(t), 13, anchor="middle")
    text(933, 96, "Effect [95% CI]", 13, anchor="end")
    for top, label in ((123, "HICO   /   84 matched, 80 controls"),
                       (332, "MirrorQA   /   609 questions"),
                       (541, "Follow-up   /   MQ72, same 609")):
        text(26, top, label, 14, 700)
    for key, color, offset in zip(("q4", "q8"), colors, (-9, 10)):
        model = data["models"][key]
        g = model["replacement"]
        entries = [(161, "Supplied wrists · final", g["final"]["matched"]),
                   (222, "Supplied wrists · action", g["action"]["matched"]),
                   (283, "Nearer vs. farther automatic", g["within"]["paired"]),
                   (370, "Mix positions · palette 0", model["mirror"]["all"]["X0"]),
                   (431, "Mix positions · palette 1", model["mirror"]["all"]["X1"]),
                   (492, "Pool both positions", model["mirror"]["all"]["P"]),
                   (579, "Question geometry P", audit["rules"]["P"]["effects"][key]["all"])]
        for y, title, d in entries:
            if key == "q4":
                text(26, y+5, title)
            e, (lo, hi) = d["pp"], d["ci"]
            assert -8 <= lo <= hi <= 10
            yy = y+offset
            svg.append(f'<path d="M{axis(lo):.2f},{yy} H{axis(hi):.2f}" stroke="{color}" stroke-width="3"/>')
            svg.append(f'<circle cx="{axis(e):.2f}" cy="{yy}" r="5" fill="{color}"/>')
            text(933, yy+4, f"{e:+.2f}  [{lo:+.2f}, {hi:+.2f}]", 13, 500, color, "end")
    text(26, 656, "HICO: fixed pose identity. MirrorQA: original dual-color baseline. Group intervals are descriptive.", 14)
    text(26, 678, "The geometry row was added after reviewing the main results. No independent test data.", 14)
    with out.open("x") as f:
        print("\n".join(svg+["</g></svg>"]), file=f)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("summary", "overlap", "out"):
        cli.add_argument(name, type=Path)
    run(**vars(cli.parse_args()))
