"""Plot selective accuracy from MQ67 aggregates. Usage: mq67_chart.py RESULTS NEW.svg."""
import argparse
import json
from pathlib import Path


def chart(report):
    out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 900 450" role="img" '
           'font-family="sans-serif" fill="#203345"><title>MirrorQA selective accuracy</title>',
           '<rect width="900" height="450" fill="#fcfbf7"/>']

    def text(x, y, name, size=14, anchor="start"):
        out.append(f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}">{name}</text>')

    text(24, 35, "MirrorQA   /   Accuracy among retained answers", 23)
    text(24, 61, "399 training questions per model. Each method ranks the same underlying answers.")
    tones = {"M": "#056960", "I": "#b94716", "Q": "#674ab1", "R": "#808a92"}
    for n, (k, label) in enumerate(zip(tones, ("Margin", "Interaction", "Question only", "Random"))):
        left = 70+206*n
        out.append(f'<path d="M{left},91 h30" stroke="{tones[k]}" stroke-width="3"/>')
        text(left+40, 96, label)
    for j, key in enumerate(("q4", "q8")):
        x = lambda t: 62+j*440+4.8*(t-25)
        y = lambda p: 365-(p-60)*5.4
        text(x(25), 130, ("Qwen3.5-4B", "Qwen3-VL-8B")[j], 16)
        for p in range(60, 101, 10):
            out.append(f'<path d="M{x(25)},{y(p)} h360" stroke="#d5dcde"/>')
            text(x(25)-6, y(p)+4, f"{p}%", 12, "end")
        for t in (25, 50, 75, 90, 100):
            text(x(t), 387, str(t), 12, "middle")
        out.append(f'<path d="M{x(75)},145 v220" stroke="#a3acb2" stroke-dasharray="4 3"/>')
        for k in ("R", "Q", "M", "I"):
            data = report["models"][key]["stats"][k]["retained"]
            pts = [(x(int(t)), y(100*data[t]/count)) for t, count in
                   sorted(report["counts"].items(), key=lambda pair: int(pair[0]))]
            seq = " ".join(f"{u:.2f},{v:.2f}" for u, v in pts)
            out.append(f'<polyline points="{seq}" stroke="{tones[k]}" stroke-width="2.6" fill="none"/>')
            for u, v in pts:
                out.append(f'<circle cx="{u:.2f}" cy="{v:.2f}" r="3" fill="{tones[k]}"/>')
    text(450, 425, "Target coverage (%)   /   Dashed line at the prespecified 75% point", 15, "middle")
    return "\n".join(out+["</svg>", ""])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("results", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    with args.output.open("x") as f:
        f.write(chart(json.loads(args.results.read_text())))
