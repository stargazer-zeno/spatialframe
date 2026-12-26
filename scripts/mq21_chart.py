"""Create the MQ21 two-panel comparison from public score.json only.

Usage: python -B scripts/mq21_chart.py score.json NEW.svg
Values represent paired changes relative to each reference, in points.
"""
import argparse
from pathlib import Path
import json
import math


def svg(result):
    models=["Qwen3-VL-8B-Instruct","Qwen3.5-4B"]
    panels=[("extra","Extra views at inference","184 hand questions","calibrated"),
            ("single","Original image only","324 hand questions","base")]
    points=[[result["models"][m][route]["plus_vs"][control]["both"] for m in models]
            for route,_,_,control in panels]
    radius=max(4, math.ceil(max(abs(v) for row in points for p in row for v in p["ci_pp"])))
    lines=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 910 415" role="img">',
           '<title>MirrorQA paired change in both-order accuracy with 95% intervals</title>',
           '<rect width="910" height="415" fill="#f6f8fa"/>',
           '<g font-family="system-ui,sans-serif">']

    def label(x,y,value,size=15,weight=400,color="#183045",align="start"):
        lines.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" '
                     f'font-weight="{weight}" text-anchor="{align}">{value}</text>')

    def rule(x,y,a,b,c,w=1):
        lines.append(f'<path d="M{x} {y}L{a} {b}" stroke="{c}" stroke-width="{w}"/>')

    label(32,38,"MirrorQA   /   Do hand interventions help?",23,650)
    label(32,66,"Change in both-order accuracy, percentage points. Whiskers show 95% prompt-cluster intervals.")
    for j,(_,title,subtitle,control) in enumerate(panels):
        x=24+j*442
        lines.append(f'<rect x="{x}" y="91" width="420" height="266" fill="white" rx="10"/>')
        label(x+20,124,title,19,630)
        label(x+20,151,subtitle+" vs "+("calibrated original" if control=="calibrated" else "ordinary training"),14)
        def px(v):
            return x+205+v*119/radius
        for v in (-radius,0,radius):
            rule(px(v),174,px(v),309,"#8393a0" if v==0 else "#dce2e7")
            label(px(v),333,f"{v:+d}" if v else "0",14,align="middle")
        for i,p in enumerate(points[j]):
            color=["#006e75","#86451f"][i]
            y=211+68*i
            label(x+21,y+6,["8B","4B"][i],18,600,color)
            a,b=map(px,p["ci_pp"])
            rule(a,y,b,y,color,2)
            for pos in (a,b):
                rule(pos,y-5,pos,y+5,color,2)
            lines.append(f'<circle cx="{px(p["delta_pp"])}" cy="{y}" r="5" fill="{color}"/>')
            label(x+400,y+6,f'{p["delta_pp"]:+.2f}',16,600,color,"end")
    label(32,389,"Positive favors the intervention. Four-fold diagnostics on previously used training data.",15)
    return "\n".join(lines+["</g>","</svg>",""])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("score",type=Path)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    with args.out.open("x",encoding="utf-8") as stream:
        stream.write(svg(json.loads(args.score.read_text())))
