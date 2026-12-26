"""Render MQ20 model counts relative to shuffled within-part calibrations.

Usage: python -B scripts/mq20_chart.py score.json NEW.svg
Reads public aggregates only. The gray band is a shuffle distribution.
"""
import argparse
import json
from pathlib import Path


def render(data):
    models = ["Qwen3-VL-8B-Instruct","Qwen3.5-4B"]
    buf = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 880 360" role="img">',
           '<title>Four answers correct out of 175 pairs, calibration vs baseline</title>',
           '<rect width="880" height="360" fill="#fafbfc"/>',
           '<g font-family="system-ui,sans-serif">']

    def label(x,y,s,size=15,color='#263849',weight=400,anchor='start'):
        buf.append(f'<text x="{x}" y="{y}" font-weight="{weight}" font-size="{size}" '
                   f'fill="{color}" text-anchor="{anchor}">{s}</text>')

    raw,cal = "#126559","#aa410e"
    label(30,37,"MirrorQA  /  175 training pairs",23,weight=650)
    label(30,66,"Both images and both answer orders correct",17)
    label(30,100,"Original",16,raw,650)
    label(135,100,"Text calibration",16,cal,650)
    label(314,100,"Gray band = 5th to 95th percentile of 999 shuffles")
    for j,m in enumerate(models):
        row = data['models'][m]
        y = 155+92*j
        label(29,y+6,("8B","4B")[j],18,weight=600)

        def xpos(value):
            return 130 + (value-50)*10

        buf.append(f'<path d="M130 {y}h650" stroke="#c2c9d1"/>')
        sim = row["null"]["four"]
        a,b = xpos(sim["p05"]),xpos(sim["p95"])
        buf.append(f'<rect x="{a}" y="{y-13}" width="{b-a}" height="26" fill="#d6dce2"/>')
        for key,color,dy in [('base',raw,-20),('question',cal,32)]:
            n = row["arms"][key]["groups"]["all"]["four"]
            x = xpos(n)
            buf.append(f'<circle cx="{x}" cy="{y}" r="5" fill="{color}"/>')
            label(x,y+dy,n,16,color,650,"middle")
    for n in range(50,116,10):
        label(xpos(n),307,n,14,anchor="middle")
    label(30,338,"Each model uses its own frozen features. Four-fold training diagnostics only.",14)
    return "\n".join(buf+["</g>","</svg>",""])


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("score",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    with args.output.open("x") as out:
        out.write(render(json.loads(args.score.read_text())))
