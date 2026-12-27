"""Draw paired differences from aggregate output. Usage: mq69_chart.py RESULTS NEW.svg."""
import argparse
import json
from pathlib import Path


def chart(data):
    models = [data["models"][k]["mirror"]["hash"] for k in ("q4", "q8")]
    metrics = [("R", "Confidence · swaps only"), ("K", "Fixed teacher traces"),
               ("J", "Resampled teacher traces"), ("W", "Random training states"),
               ("Y", "Final-answer teacher"), ("C", "Confidence · two checks"),
               ("L", "Confidence + learned revision"), ("F", "Always swap")]
    values = [v for k, _ in metrics for m in models for v in m["gaps"][k]["ci"]]
    limit = max(4, 1+int(max(map(abs, values))))
    x = lambda v: 463+167*v/limit
    out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 884 586" role="img" '
           'font-family="sans-serif" fill="#182d46"><title>MirrorQA paired differences</title>',
           '<rect width="884" height="586" fill="#fafbf9"/>']
    def label(a, b, s, size=14, align="start", color="#182d46"):
        out.append(f'<text x="{a}" y="{b}" text-anchor="{align}" font-size="{size}" fill="{color}">{s}</text>')
    label(20, 34, "MirrorQA   /   Does learning when to check help?", 23)
    label(20, 62, "609 train questions    ·    controller minus comparator, percentage points")
    colors = ["#057468", "#973d5c"]
    for i, k in enumerate(("4B", "8B")):
        label(697+85*i, 62, "● "+k, 16, color=colors[i])
    for t in range(-limit, limit+1):
        ink = "#27405c" if t == 0 else "#dce4e7"
        out.append(f'<path d="M{x(t)},87 V511" stroke="{ink}"/>')
        label(x(t), 531, t, 12, "middle")
    for i, (k, name) in enumerate(metrics):
        y = 109+i*54
        label(20, y+5, name)
        for j, model in enumerate(models):
            v = model["gaps"][k]
            p, (a, b) = v["pp"], v["ci"]
            h = y-10+j*20
            ink = colors[j]
            out.append(f'<path d="M{x(a)},{h} H{x(b)}" stroke="{ink}" stroke-width="2.5"/>')
            out.append(f'<circle cx="{x(p)}" cy="{h}" r="4.2" fill="{ink}"/>')
            label(860, h+5, f"{p:+.2f}  [{a:.2f}, {b:.2f}]", 13, "end", ink)
    label(20, 565, "95% paired intervals over 484 groups. Equal inputs except always swap (1,136 vs 1,026).")
    return "\n".join(out+["</svg>", ""])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("results", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    with args.output.open("x") as f:
        f.write(chart(json.loads(args.results.read_text())))
