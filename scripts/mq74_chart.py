"""Generate MQ74 path decomposition. Usage: mq74_chart.py SUMMARY NEW.svg."""
import argparse
import json
from pathlib import Path


def chart(data):
    labels = ["Both correct", "Both wrong", "Action only wrong", "Identity only wrong"]
    keys = ["both_right", "both_wrong", "only_action_wrong", "only_identity_wrong"]
    colors = ["#15634f", "#bc573d", "#a76e0d", "#4f5d87"]
    a = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 920 414" role="img" '
         'font-family="sans-serif"><title>When the identity decoder changes</title>',
         '<rect width="920" height="414" fill="#f8fafb"/>']
    def label(x, y, s, size=15, fill="#162b46", anchor="start"):
        a.append(f'<text x="{x}" y="{y}" fill="{fill}" text-anchor="{anchor}" '
                 f'font-size="{size}">{s}</text>')
    label(30, 43, "Same action prediction, different identity decoder", 25)
    label(30, 73, "84 HICO training photos with wrist candidates and an available pose estimate")
    for j, (name, color) in enumerate(zip(labels, colors)):
        x = [30, 218, 389, 636][j]
        a.append(f'<rect x="{x}" y="97" width="13" height="13" fill="{color}"/>')
        label(x+22, 109, name)
    label(885, 140, "Final hits", 14, anchor="end")
    for i, key in enumerate(("q4", "q8")):
        for j, kind in enumerate(("common", "pose")):
            r = data["paths"][key][kind]
            y, x = 168+105*i+40*j, 210
            label(30, y+5, key[1]+"B    "+("Model identity", "Pose identity")[j])
            for s, c in zip(keys, colors):
                n = r[s]
                w = n*7
                a.append(f'<rect x="{x}" y="{y-14}" width="{w}" height="28" fill="{c}"/>')
                if n:
                    label(x+w/2, y+5, n, 13, "#fff", "middle")
                x += w
            label(878, y+5, r["correct"], 17, anchor="end")
    label(30, 367, "Both correct and both wrong lead to the recorded answer. Counts use linked annotation proxies.")
    label(30, 392, "The 28 photos without a usable pose estimate are outside this comparison.", 14)
    return "\n".join(a+["</svg>", ""])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("summary", type=Path)
    cli.add_argument("svg", type=Path)
    args = cli.parse_args()
    with args.svg.open("x") as f:
        f.write(chart(json.loads(args.summary.read_text())))
