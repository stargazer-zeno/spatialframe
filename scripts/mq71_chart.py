"""Plot agent effects vs two controls. Usage: mq71_chart.py RESULTS NEW.svg."""
import argparse
import json
from pathlib import Path


def chart(data):
    out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 880 526" role="img" '
           'font-family="sans-serif" fill="#132c47"><title>Effect of joint training</title>',
           '<rect width="880" height="526" fill="#f9fcfd"/>']
    def label(x, y, s, size=14, anchor="start", color="#132c47"):
        out.append(f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" '
                   f'fill="{color}">{s}</text>')
    label(24, 36, "Can hand pose improve review decisions?", 24)
    label(24, 64, "Joint policy minus control   /   all questions, percentage points", 15)
    label(24, 90, "Paired 95% intervals over training groups. Panels use different scales.", 14)
    for n, (tag, title, scale) in enumerate((("mirror", "MirrorQA    ·    609 questions", 2),
                                             ("held", "HICO    ·    114 held-out photos", 10))):
        entries = []
        for key in ("q4", "q8"):
            v = data["models"][key][tag]["hash"]
            for arm in ("R", "B"):
                g = v["gaps"]["all"][arm]
                entries.append((g["pp"], g["ci"]))
        limit = max(scale, 1+int(max(abs(v) for _, ci in entries for v in ci)))
        x = lambda p: 427+p*193/limit
        y = 124+202*n
        label(24, y, title, 17)
        for p in (-limit, -limit/2, 0, limit/2, limit):
            ink = "#566879" if p == 0 else "#d8e1e9"
            out.append(f'<path d="M{x(p)},{y+14} v124" stroke="{ink}"/>')
            label(x(p), y+156, f"{p:g}", 12, "middle")
        for i, (p, (a, b)) in enumerate(entries):
            h = y+31+30*i
            color = ("#096b63", "#983b50")[i//2]
            label(24, h+5, ("4B", "8B")[i//2]+"   /   "+("Swap rule", "No curl")[i%2], color=color)
            out.append(f'<path d="M{x(a)},{h} H{x(b)}" stroke="{color}" stroke-width="3"/>')
            out.append(f'<circle cx="{x(p)}" cy="{h}" fill="{color}" r="4.5"/>')
            label(853, h+5, f"{p:+.2f}  [{a:.2f}, {b:.2f}]", 14, "end", color)
    return "\n".join(out+["</svg>", ""])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("results", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    with args.output.open("x") as f:
        f.write(chart(json.loads(args.results.read_text())))
