"""Visualize person-weighted changes under opposite and same camera order.

python3 -BI scripts/mq194_plot.py RESULTS_JSON NEW_SVG
Input is the aggregate MQ194 paired report. Output is a self-contained SVG.
"""
import json
import sys
import math
from pathlib import Path


def draw(data):
    if data["order"]!=["C","G","D","T","S","R"] or data["primary"]!="LR_reverse":
        raise ValueError("method order")
    fig = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1100 708" width="1100" height="708">',
           '<title>Does three-view training help under a change of viewpoint?</title>',
           '<desc>Point estimates and participant intervals for six regressions. '
           'The second panel shows changes by person.</desc>',
           '<rect width="1100" height="708" fill="#f8f8f4"/>']
    ink,muted,teal,red = "#132f43","#455e6d","#006d63","#af452d"

    def label(x,y,s,size=17,color=ink,weight=400,anchor="start"):
        fig.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" font-weight="{weight}" '
                   f'font-family="DejaVu Sans,sans-serif" text-anchor="{anchor}">{s}</text>')

    def bar(x,y,width,height,c):
        fig.append(f'<rect x="{x}" y="{y}" width="{width}" height="{height}" fill="{c}"/>')

    def dot(x,y,r,c):
        fig.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{c}"/>')

    def stroke(x,y,x2,y2,c,w):
        fig.append(f'<line x1="{x}" y1="{y}" x2="{x2}" y2="{y2}" stroke="{c}" stroke-width="{w}"/>')

    rev,stable = (data["groups"][k] for k in ("LR_reverse","LR_same"))
    if [row[0] for row in rev["subjects"]] != [row[0] for row in stable["subjects"]]:
        raise ValueError("person order")
    arms = ("G","D","T","S","R")
    grouped = ((rev,teal,-9),(stable,red,9))
    names = ("Joint geometry","Diagonal only","Shifted time","Sign projection","Reverse weight")
    label(43,43,"SPATIALFRAME    /    MQ194      •      ASPSET-510 TRAINING SKELETONS",16,teal,700)
    label(43,92,"Can joint training recover a change in depth order?",32,ink,700)
    label(43,130,"Change in both-camera accuracy vs distance regression, in percentage points",19,muted)
    dot(53,175,6,teal)
    dot(454,175,6,red)
    label(70,181,f'Opposite order   /   {rev["n"]:,} pairs',18,teal,700)
    label(471,181,f'Same order   /   {stable["n"]:,} pairs',18,red,700)
    bar(43,206,1012,1,"#c6d1d1")
    label(43,244,"Average over people",21,ink,700)
    label(43,272,"Lines show 95% participant bootstrap intervals",16,muted)
    def delta(r):
        _,n,c,g,*_ = r
        return (g-c)*100/n
    extent = max(abs(v) for arm in arms for q,_,_ in grouped
                 for v in q["changes"][arm+"-C"]["uncertainty"]["interval_pp"])
    limit = max(.5,math.ceil(2.*extent)/2.)
    left = lambda z: 394+162*z/limit
    for z in (-limit,0.,limit):
        stroke(left(z),292,left(z),559,muted if z==0 else "#dce4e4",1)
        label(left(z),581,f"{z:g}",14,muted,400,"middle")
    for row,(k,name) in enumerate(zip(arms,names,strict=True)):
        y = 318+54*row
        label(43,y+6,name,17,ink,700 if k=="G" else 400)
        for q,c,dy in grouped:
            v = q["changes"][k+"-C"]
            a,b = v["uncertainty"]["interval_pp"]
            stroke(left(a),y+dy,left(b),y+dy,c,2)
            dot(left(v["macro_pp"]),y+dy,5,c)
            label(574,y+dy+5,f'{v["macro_pp"]:+.2f}',14,c,700)
    bar(646,222,1,359,"#c6d1d1")
    label(673,244,"Joint geometry by person",21,ink,700)
    label(673,272,"One row per held-out person",16,muted)
    spread = max(abs(delta(r)) for q,_,_ in grouped for r in q["subjects"])
    bound = max(.5,math.ceil(spread*2)/2.)
    right = lambda z: 886+149*z/bound
    for z in (-bound,0.,bound):
        stroke(right(z),292,right(z),559,muted if z==0 else "#dce4e4",1)
        label(right(z),581,f"{z:g}",14,muted,400,"middle")
    for i,(a,b) in enumerate(zip(rev["subjects"],stable["subjects"],strict=True)):
        y = 301+i*20.8
        label(695,y+5,str(a[0]+1),14,muted,400,"middle")
        x1,x2 = right(delta(a)),right(delta(b))
        stroke(x1,y-3,x2,y+3,"#b4bec5",1.5)
        dot(x1,y-3,4.4,teal)
        dot(x2,y+3,4.4,red)
    bar(43,604,1012,1,"#c6d1d1")
    label(43,644,"Both views must be correct. Each prediction sees one pose. Training uses three cameras.",18,ink,700)
    label(43,677,"Large depth gaps only. Training folds overlap. No image or QA scores.",16,muted)
    return "\n".join(fig+["</svg>"])


if __name__=="__main__":
    with Path(sys.argv[2]).open("x") as f:
        print(draw(json.loads(Path(sys.argv[1]).read_bytes())),file=f)
